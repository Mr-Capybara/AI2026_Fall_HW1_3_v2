"""公开自检：构造题接受多个正确答案，FFN、LoRA与解码按机制核对。"""

import copy
import math
import unittest

from attention import attend, softmax
from generator import VERSION, check_answer, generate_question, identity, parse_number, parse_vector


def filled_answers(expected, scale=1):
    """仅供公开程序自检使用；构造两组不同的可行 query。"""
    result = {}
    for key, value in expected.items():
        if isinstance(value, dict) and value['check'] == 'query':
            result[key] = ','.join(str(x * scale) for x in value['example'])
        elif isinstance(value, dict) and value['check'] == 'token_set':
            result[key] = ','.join(reversed(value['tokens']))
        elif not isinstance(value, dict):
            result[key] = value
    for key, value in expected.items():
        if not isinstance(value, dict) or value['check'] != 'attention_output':
            continue
        query = parse_vector(result[value['query_field']])
        output = []
        for start, stop in value['heads']:
            scores = [sum(query[j] * row[j] for j in range(start, stop)) / math.sqrt(stop-start)
                      for row in value['keys']]
            exps = [math.exp(x-max(scores)) for x in scores]
            weights = [x/sum(exps) for x in exps]
            output.extend(sum(weight * row[j] for weight, row in zip(weights, value['values']))
                          for j in range(start, stop))
        result[key] = ','.join(str(x) for x in output)
    return result


class CalculationTests(unittest.TestCase):
    def setUp(self):
        self.request = {'student_id':'2026012345'}
        self.question, self.expected = generate_question(self.request)
        self.answers = filled_answers(self.expected)

    def test_version_and_reproducibility(self):
        self.assertEqual(generate_question(self.request), (self.question, self.expected))
        self.assertEqual(self.question['identity']['version'], VERSION)
        for version in ['2026-fall-hw3-v1', '2026-fall-hw3-v2', '2026-fall-hw2-v3']:
            with self.assertRaises(ValueError):
                identity(student_id='2026012345', version=version)
        other, _ = generate_question({'student_id':'2026012346'})
        self.assertNotEqual(other['question_id'], self.question['question_id'])

    def test_many_ids_multiple_valid_constructions_and_points(self):
        for number in range(100):
            q, expected = generate_question({'student_id':str(2026000000+number)})
            self.assertEqual([s['points'] for s in q['sections']], [7,8,8,7,6,4])
            self.assertEqual(sum(s['points'] for s in q['sections']), 40)
            self.assertNotIn('example', str(q))
            for s in q['sections']:
                self.assertEqual(sum(f['points'] for f in s['fields']), s['points'])
                for f in s['fields']:
                    if f['kind']=='choice':
                        self.assertIn(expected[f['id']], [o['value'] for o in f['options']])
            for scale in [1, 0.5]:
                answers=filled_answers(expected, scale)
                result=check_answer(q['identity'], answers)
                self.assertTrue(result['all_correct'], (number,scale,result))
                self.assertEqual([t['earned'] for t in result['topics'].values()], [15,25])

    def test_query_constraints_and_output_depend_on_students_query(self):
        for key in ['atA.query','atB.query']:
            for vector in ['0,0,0,0', '2,2,2,2']:
                answers={**self.answers,key:vector}
                self.assertEqual(check_answer(self.request,answers)['fields'][key]['state'],'wrong')
            vector=parse_vector(self.answers[key])
            answers={**self.answers,key:','.join(str(-x) for x in vector)}
            self.assertEqual(check_answer(self.request,answers)['fields'][key]['state'],'wrong')
        changed=filled_answers(self.expected,0.5)
        changed['atA.output']=self.answers['atA.output']
        self.assertEqual(check_answer(self.request,changed)['fields']['atA.output']['state'],'wrong')
        changed['atA.query']=''
        self.assertEqual(check_answer(self.request,changed)['fields']['atA.output']['state'],'invalid')

    def test_ffn_positions_sharing_and_gradient_contributions(self):
        d=self.question['sections'][0]['display_data']
        w1=[[1.]*d['d'] for _ in range(d['hidden'])]
        w2=[[1.]*d['hidden'] for _ in range(d['d'])]
        def linear(w,x):
            return [sum(a*b for a,b in zip(row,x)) for row in w]
        def ffn(xs,weights=w1):
            return [linear(w2,[max(0.,z) for z in linear(weights,x)]) for x in xs]
        xs=[[1.]*d['d'] for _ in range(d['n'])]
        changed=copy.deepcopy(xs);changed[d['token']-1][0]+=1
        before,after=ffn(xs),ffn(changed)
        self.assertEqual([i+1 for i in range(d['n']) if before[i]!=after[i]],[d['token']])
        self.assertEqual(sum(map(len,w1))+sum(map(len,w2)),self.expected['nnA.params'])
        xs[d['token']-1]=[-1.]*d['d']
        shifted=copy.deepcopy(w1);eps=1e-4;shifted[d['unit']-1][0]+=eps
        before,after=ffn(xs),ffn(xs,shifted)
        self.assertEqual(before[d['token']-1],after[d['token']-1])
        self.assertGreater(sum(map(sum,after))-sum(map(sum,before)),0)
        self.assertEqual(self.expected['nnA.gradient'],'local_zero')

    def test_lora_initialization_gradients_and_weight_merge(self):
        w0=[[1.,2.],[3.,4.]];a=[[1.,-1.]];b=[[0.],[0.]]
        x=[2.,1.];g=[1.,2.]
        def linear(w,v):
            return [sum(p*q for p,q in zip(row,v)) for row in w]
        def output(a,b):
            return [u+v for u,v in zip(linear(w0,x),linear(b,linear(a,x)))]
        def loss(a,b):
            return sum(p*q for p,q in zip(g,output(a,b)))
        self.assertEqual(output(a,b),linear(w0,x))
        eps=1e-5
        def derivatives(a,b):
            gradients=[]
            for target in [0,1]:
                grad=[]
                for i,row in enumerate([a,b][target]):
                    for j in range(len(row)):
                        aa,bb=copy.deepcopy(a),copy.deepcopy(b)
                        [aa,bb][target][i][j]+=eps
                        grad.append((loss(aa,bb)-loss(a,b))/eps)
                gradients.append(grad)
            return gradients
        da,db=derivatives(a,b)
        self.assertTrue(all(abs(z)<1e-8 for z in da))
        self.assertTrue(any(abs(z)>1e-5 for z in db))
        self.assertTrue(all(abs(z)<1e-8 for grad in derivatives([[0.,0.]],b) for z in grad))
        b=[[.25],[-.5]]
        merged=[[w0[i][j]+b[i][0]*a[0][j] for j in range(2)] for i in range(2)]
        self.assertEqual(output(a,b),linear(merged,x))
        self.assertEqual(self.expected['nnB.gradient'],'a_zero')
        self.assertEqual(self.expected['nnB.both_zero'],'stuck')
        self.assertEqual(self.expected['nnB.merge'],'same')

    def test_decoding_support_and_beam_are_independently_enumerated(self):
        for number in range(50):
            q,a=generate_question({'student_id':str(2026200000+number)})
            s=next(s for s in q['sections'] if s['id']=='atC')
            ranked=sorted([(name,int(pct.rstrip('%'))) for name,pct in s['table']['rows']],key=lambda pair:-pair[1])
            self.assertEqual(a['atC.greedy'],ranked[0][0])
            self.assertEqual(set(a['atC.topk']['tokens']),{name for name,_ in ranked[:s['display_data']['k']]})
            kept=a['atC.topp']['tokens'];threshold=s['display_data']['threshold']*100
            self.assertGreaterEqual(sum(p for name,p in ranked if name in kept),threshold)
            self.assertLess(sum(p for name,p in ranked if name in kept)-ranked[len(kept)-1][1],threshold)
            d=next(s for s in q['sections'] if s['id']=='atD')['display_data']
            paths={'A→X':d['pa']*d['pax'],'A→Y':d['pa']*(1-d['pax']),
                   'B→X':(1-d['pa'])*d['pbx'],'B→Y':(1-d['pa'])*(1-d['pbx'])}
            self.assertEqual(max(paths,key=paths.get),a['atD.beam'])
            self.assertGreater(paths[a['atD.beam']],paths[a['atD.greedy']])

    def test_partial_scores_recheck_and_token_order(self):
        result=check_answer(self.request,{})
        self.assertEqual(sum(s['earned'] for s in result['sections'].values()),0)
        answers={**self.answers,'nnB.gradient':'both_zero'}
        result=check_answer(self.request,answers)
        self.assertEqual(result['topics']['nn']['earned'],13)
        self.assertTrue(result['topics']['at']['passed'])
        self.assertTrue(check_answer(self.request,self.answers,'atA')['sections']['atA']['passed'])
        with self.assertRaises(ValueError):
            check_answer(self.request,{},'nnC')
        answers={**self.answers,'atC.topk':'A,A'}
        self.assertEqual(check_answer(self.request,answers)['fields']['atC.topk']['state'],'invalid')

    def test_numbers_vectors_and_rounding(self):
        self.assertEqual(parse_number('1/3'),1/3)
        self.assertEqual(parse_vector('(1/2，0，-1/2，0)'),[0.5,0,-0.5,0])
        for value in ['0,0', '0,0,0,NaN','0,0,0,Infinity']:
            with self.assertRaises(ValueError):
                parse_vector(value)
        answers={key:(','.join(str(round(x,3)) for x in parse_vector(value))
                      if self.expected[key].get('check')=='attention_output' else value)
                 if isinstance(self.expected[key],dict) else
                 (str(round(value,3)) if isinstance(value,(int,float)) else value)
                 for key,value in self.answers.items()}
        self.assertTrue(check_answer(self.request,answers)['all_correct'])
        answers['atA.query']='NaN,0,0,0'
        self.assertEqual(check_answer(self.request,answers)['fields']['atA.query']['state'],'invalid')


if __name__=='__main__':
    unittest.main()
