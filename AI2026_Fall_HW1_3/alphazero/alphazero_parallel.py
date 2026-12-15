import multiprocessing.connection
from env.base_env import BaseGame, DRAW, ResultCounter
from torch.nn import Module
from model.net_trainer import ModelTrainer, ModelTrainingConfig
from model.linear_model import NumpyLinearModel
from model.linear_model_trainer import NumpyLinearModelTrainer
from model.example_net import *
from mcts import puct_mcts
from self_play import execute_episode as execute_self_play, augment_examples
from draw_elo import draw as draw_elo_curve

import torch
import multiprocessing, os, time, sys, json
import dill, pickle
import traceback

import numpy as np
import random
import copy
from tqdm import tqdm
from random import shuffle
from players import PUCTPlayer, RandomPlayer, AlphaBetaPlayer
from alphazero import AlphaZeroConfig

from pit_puct_mcts import multi_match

import logging
logger = logging.getLogger(__name__)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
logger.addHandler(console_handler)
logger.setLevel(logging.INFO)

def safe_del(self):
    try:
        if not self.closed:
            self._close()
    except Exception:
        pass 

multiprocessing.connection.Connection.__del__ = safe_del

class ans_pack:
    def __init__(self, r=(0, 0, 0)):
        self.n_p1_win = r[0]
        self.n_p2_win = r[1]
        self.n_draw = r[2]
    def add(self, r):
        self.n_p1_win += r[0]
        self.n_p2_win += r[1]
        self.n_draw += r[2]
    def tolist(self):
        return self.n_p1_win, self.n_p2_win, self.n_draw

def receive_worker_result(conn):
    result = conn.recv()
    if isinstance(result, Exception):
        raise result
    return result

class AlphaZeroParallelConfig(AlphaZeroConfig):
    def __init__(
        self, 
        n_train_iter:int=300,
        n_match_train:int=20,
        n_match_update:int=20,
        n_match_eval:int=20,
        max_queue_length:int=8000,
        update_threshold:float=0.501,
        n_search:int=200, 
        temperature:float=1.0, 
        C:float=1.0,
        checkpoint_path:str="checkpoint"
    ):
        self.n_train_iter = n_train_iter
        self.n_match_train = n_match_train
        self.max_queue_length = max_queue_length
        self.n_match_update = n_match_update
        self.n_match_eval = n_match_eval
        self.update_threshold = update_threshold
        self.n_search = n_search
        self.temperature = temperature
        self.C = C
        
        self.checkpoint_path = checkpoint_path

def execute_episode_worker(
    conn:multiprocessing.connection.Connection, 
    env_builder,
    net_builder, 
    mcts_config:puct_mcts.MCTSConfig, 
    id:int, 
    seed:int,
    checkpoint_path:str="",
    worker_device:str="auto",
    cpu_threads:int=1,
    ):
    logger.debug(f"[Worker {id}] Initializing worker {id}")
    st0 = time.time()
    env_builder = dill.loads(env_builder)
    net_builder = dill.loads(net_builder)
    root_env:BaseGame = env_builder()
    torch.set_num_threads(cpu_threads)
    if worker_device != "cpu" and torch.cuda.is_available():
        num_gpu = torch.cuda.device_count()
        gpu_id = (id + 1) % num_gpu
        logger.debug(f"[Worker {id}] num_gpu={num_gpu} id={id} gpu={gpu_id}")
        # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(gpu_id)
    else:
        device = "cpu"
    # input()
    net = net_builder(device)
    opp_net = net.copy()
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    logger.debug(f"[Worker {id}] Worker {id} is Ready (init_time={time.time()-st0:.3f})")
    try:
        while True:
            try:
                command, args = conn.recv()
                
                if command == 'close':
                    
                    return
                
                if command == 'run':
                    logger.debug(f"[Worker {id}] Start collect {int(args)} episodes")
                    st0 = time.time()
                    all_examples = []
                    all_episode_len = []
                    result_counter = ResultCounter()
                    
                    for e in range(int(args)):
                        config = copy.copy(mcts_config)
                        config.with_noise = True
                        episode_seed = int(np.random.randint(0, 2**32))
                        examples, record = execute_self_play(root_env, net, config, seed=episode_seed)
                        all_examples.extend(augment_examples(examples))
                        all_episode_len.append(len(record['moves']))
                        result_counter.add(record['winner'] or DRAW, 1)
                    logger.debug(f"[Worker {id}] Finished {int(args)} episodes (length={all_episode_len}) in {time.time()-st0:.3f}s, {result_counter}")
                    conn.send((all_examples, result_counter))
                    
                if command == 'load_net':
                    file_name = str(args)
                    if not file_name or file_name == 'None':
                        file_name = 'best.pth.tar'
                    net.load_checkpoint(folder=checkpoint_path, filename=file_name)
                    logger.debug(f"[Worker {id}] Loaded net from {checkpoint_path}")
                
                if command == 'load_opp_net':
                    file_name = str(args)
                    if not file_name:
                        file_name = 'temp.pth.tar'
                    opp_net.load_checkpoint(folder=checkpoint_path, filename=file_name)
                    logger.debug(f"[Worker {id}] Loaded net from {checkpoint_path}")
                
                if command == 'pit_opp':
                    n_run = int(args)
                    logger.debug(f"[Worker {id}] Start evaluating for {int(args)} round")
                    last_mcts_player = PUCTPlayer(mcts_config, opp_net, deterministic=False)
                    current_mcts_player = PUCTPlayer(mcts_config, net, deterministic=False)
                    ret = multi_match(root_env.fork(), last_mcts_player, current_mcts_player, n_run, disable_tqdm=True)
                    logger.debug(f"[Worker {id}] Finished evaluating for {int(args)} round")
                    conn.send(ret)
                
                if command == 'pit_eval':
                    n_run = int(args)
                    logger.debug(f"[Worker {id}] Start evaluating for {int(args)} round")
                    opponent = RandomPlayer()
                    current_mcts_player = PUCTPlayer(mcts_config, net, deterministic=True)
                    ret = multi_match(root_env.fork(), current_mcts_player, opponent, n_run, disable_tqdm=True)
                    logger.debug(f"[Worker {id}] Finished evaluating for {int(args)} round")
                    conn.send(ret)
                    
                    
            except Exception as e:
                print(e)
                traceback.print_exc()
                print(f"[Worker {id}] shutting down worker-{id}")
                # 将未完成的 HW2 函数等异常传回主进程，避免主进程一直等待。
                conn.send(e)
    finally:
        if locals().get('env_worker'):
            conn.close()

class AlphaZeroParallel:
    def __init__(self, env:BaseGame, net_builder, config:AlphaZeroConfig, n_worker:int, seed:int=None, worker_device:str="auto", cpu_threads:int=1):
        self.env = env
        self.net = net_builder()
        self.last_net = self.net.copy()
        self.config = config
        self.mcts_config = puct_mcts.MCTSConfig(
            C=config.C, 
            n_search=config.n_search, 
            temperature=config.temperature
        )
        assert n_worker > 0
        self.n_worker = n_worker
        self.mcts_config.with_noise = False
        self.mcts = None
        self.train_eamples_queue = []  # history of examples from args.numItersForTrainExamplesHistory latest iterations
        param_list = self.env.init_param_list()
        env_builder = lambda: self.env.__class__(*param_list)
        
        if seed is None:
            seed = 0
        
        ctx = torch.multiprocessing.get_context("spawn")
        self.pipes = [ctx.Pipe() for _ in range(self.n_worker)]
        self.workers = [ctx.Process(
            target=execute_episode_worker,
            args=(
                child_conn,
                dill.dumps(env_builder, recurse=True),
                dill.dumps(net_builder, recurse=True),
                self.mcts_config,
                i,
                seed + i,
                self.config.checkpoint_path,
                worker_device,
                cpu_threads,
            ),
        ) for i, (_, child_conn) in enumerate(self.pipes)]
        logger.debug(f"[AlphaZeroParallel] Created {self.n_worker} workers")
        for worker in self.workers:
            worker.start()
        logger.debug(f"[AlphaZeroParallel] Started {self.n_worker} workers")
        
    
    def execute_episode_parallel(self):
        start_search_t = time.time()
        train_examples = []
        n = self.config.n_match_train
        repeat_num = [n // self.n_worker + int(i < (n % self.n_worker)) for i in range(self.n_worker)]
        for work_cnt, (parent_pipe, _) in zip(repeat_num, self.pipes):
            if work_cnt <= 0:
                continue
            parent_pipe.send(('load_net', ""))
            parent_pipe.send(('run', work_cnt))
        result_counter = ResultCounter()
        for work_cnt, (parent_pipe, _) in zip(repeat_num, self.pipes):
            if work_cnt <= 0:
                continue
            result, cnt = receive_worker_result(parent_pipe)
            train_examples += result
            result_counter.merge_with(cnt)
        logger.info(f"[AlphaZeroParallel] Finished {n} episodes ({len(train_examples)} examples) in {time.time()-start_search_t:.3f}s, {result_counter}")
        return train_examples
    
    def pit_with_last(self, n_run:int, opp_checkpt_filename:str, current_checkpt_filename:str, show_log:bool=True, no_detail:bool=True):
        assert n_run % 2 == 0
        n_run = n_run // 2
        repeat_num = [n_run // self.n_worker + int(i < (n_run % self.n_worker)) for i in range(self.n_worker)]
        if show_log:
            logger.info(f"[AlphaZeroParallel] Start evaluating with last best model for {n_run*2} round")
        for work_cnt, (parent_pipe, _) in zip(repeat_num, self.pipes):
            if work_cnt <= 0:
                continue
            parent_pipe.send(('load_net', current_checkpt_filename))
            parent_pipe.send(('load_opp_net', opp_checkpt_filename))
            parent_pipe.send(('pit_opp', work_cnt*2))
        total_result = ans_pack()
        first_result = ans_pack()
        latter_result = ans_pack()
        for work_cnt, (parent_pipe, _) in zip(repeat_num, self.pipes):
            if work_cnt <= 0:
                continue
            r, first, latter = receive_worker_result(parent_pipe)
            total_result.add(r)
            first_result.add(first)
            latter_result.add(latter)
        result = [total_result.tolist(), first_result.tolist(), latter_result.tolist()]
        if no_detail:
            return result[0]
        return result
    
    def evaluate(self, show_log:bool=True, checkpoint_filename:str='best.pth.tar'):
        n_run = self.config.n_match_eval
        assert n_run % 2 == 0
        n_run = n_run // 2
        repeat_num = [n_run // self.n_worker + int(i < (n_run % self.n_worker)) for i in range(self.n_worker)]
        if show_log:
            logger.info(f"[AlphaZeroParallel] Start evaluating with baseline for {n_run*2} round")
        for work_cnt, (parent_pipe, _) in zip(repeat_num, self.pipes):
            if work_cnt <= 0:
                continue
            parent_pipe.send(('load_net', checkpoint_filename))
            parent_pipe.send(('pit_eval', work_cnt*2))
        
        total_result = ans_pack()
        first_result = ans_pack()
        latter_result = ans_pack()
        for work_cnt, (parent_pipe, _) in zip(repeat_num, self.pipes):
            if work_cnt <= 0:
                continue
            r, first, latter = receive_worker_result(parent_pipe)
            total_result.add(r)
            first_result.add(first)
            latter_result.add(latter)
        result = [total_result.tolist(), first_result.tolist(), latter_result.tolist()]
        if show_log:
            logger.info(f"[EVALUATION RESULT]: win{result[0][0]}, lose{result[0][1]}, draw{result[0][2]}")
            logger.info(f"[EVALUATION RESULT]:(first)  win{result[1][0]}, lose{result[1][1]}, draw{result[1][2]}")
            logger.info(f"[EVALUATION RESULT]:(second) win{result[2][0]}, lose{result[2][1]}, draw{result[2][2]}")
        return result
    
    def learn(self):
        metrics = []
        self.net.save_checkpoint(folder=self.config.checkpoint_path, filename='best.pth.tar')
        self.net.save_checkpoint(folder=self.config.checkpoint_path, filename=f'iter_{0:04d}.pth.tar')
        baseline, _, _ = self.evaluate()
        metrics.append(dict(iteration=0, accepted=True, wins=baseline[0], losses=baseline[1], draws=baseline[2], seconds=0.0))
        metrics_path = os.path.join(self.config.checkpoint_path, 'training_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        for iter in range(1, self.config.n_train_iter + 1):
            st = time.time()
            logger.info(f"------ Start Self-Play Iteration {iter} ------")
            
            # collect new examples
            self.train_eamples_queue += self.execute_episode_parallel()
            
            # pop old examples
            if len(self.train_eamples_queue) > self.config.max_queue_length:
                self.train_eamples_queue = self.train_eamples_queue[-self.config.max_queue_length:]
            
            # shuffle examples for training
            train_data = copy.copy(self.train_eamples_queue)
            shuffle(train_data)
            logger.info(f"[TRAIN DATA SIZE]: {len(train_data)}")
            
            # with open(os.path.join(self.config.checkpoint_path, f'buffer_iter-{iter:04d}.pickle'), 'wb') as handle:
            #     pickle.dump(train_data, handle, protocol=pickle.HIGHEST_PROTOCOL)
            
            # train current net
            self.net.train(train_data)
            
            # evaluate current net
            self.net.save_checkpoint(folder=self.config.checkpoint_path, filename='temp.pth.tar')
            
            result = self.pit_with_last(self.config.n_match_update, 'best.pth.tar', 'temp.pth.tar')
            # win_rate = result[1] / sum(result)
            total_win_lose = result[0] + result[1]
            win_rate = result[1] / total_win_lose if total_win_lose > 0 else 1
            logger.info(f"[EVALUATION RESULT]: currrent_win{result[1]}, last_win{result[0]}, draw{result[2]}; win_rate={win_rate:.3f}")
            
            accepted = win_rate > self.config.update_threshold
            if accepted:
                self.net.save_checkpoint(folder=self.config.checkpoint_path, filename='best.pth.tar')
                self.net.save_checkpoint(folder=self.config.checkpoint_path, filename=f'iter_{iter:04d}.pth.tar')
                logger.info(f"[ACCEPT NEW MODEL]")
            else:
                self.net.load_checkpoint(folder=self.config.checkpoint_path, filename='best.pth.tar')
                logger.info(f"[REJECT NEW MODEL]")
            # 每轮都评测当前 best，包括未接受更新的轮次，完整保留训练轨迹。
            baseline, first, second = self.evaluate()
            elapsed = time.time() - st
            metrics.append(dict(iteration=iter, accepted=accepted, wins=baseline[0], losses=baseline[1], draws=baseline[2], black=list(first), white=list(second), update=list(result), seconds=elapsed, samples=len(train_data), training_losses=self.net.last_train_metrics))
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"------ Finished Self-Play Iteration {iter} in {elapsed:.3f}s ------\n")
    
    def round_robin(self, K:int=20, window_size:int=None):
        assert K % 2 == 0
        
        all_checkpoints = [i for i in os.listdir(self.config.checkpoint_path) if i.endswith('.pth.tar') and i.startswith('iter_')]
        all_checkpoints.sort(key=lambda x:int(x.split('_')[-1].split('.')[0]))
        print("Test all checkpoints:", all_checkpoints)
        
        results = []
        if window_size is None:
            window_size = len(all_checkpoints)
        tasks = []
        for i, ckpt_i in enumerate(all_checkpoints[1:]):
            for ckpt_j in all_checkpoints[max(0, i-window_size+1):i+1]:
                tasks.append([ckpt_i, ckpt_j])
        for ckpt_i, ckpt_j in tqdm(tasks, desc="Evaluate all checkpoints with each other"):
            result, first_result, second_result = self.pit_with_last(K, ckpt_i, ckpt_j, show_log=False, no_detail=False)
            results.append({
                    "p1":ckpt_i, "p2":ckpt_j,
                    "p1_win":first_result[0], "p2_win":first_result[1], "draw":first_result[2]
                })
            results.append({
                    "p1":ckpt_j, "p2":ckpt_i,
                    "p1_win":second_result[1], "p2_win":second_result[0], "draw":second_result[2]
                })
        for ckpt_i in tqdm(all_checkpoints, desc="Evaluate all checkpoints with baseline"):
            # 评测在工作进程执行，需显式传入当前历史模型，避免重复评测 best。
            result, first_result, second_result = self.evaluate(show_log=False, checkpoint_filename=ckpt_i)
            results.append({
                    "p1":ckpt_i, "p2":"baseline",
                    "p1_win":first_result[0], "p2_win":first_result[1], "draw":first_result[2]
                })
            results.append({
                    "p1":"baseline", "p2":ckpt_i,
                    "p1_win":second_result[1], "p2_win":second_result[0], "draw":second_result[2]
                })
        logger.info("[round_robin] All done.")
        return results

    def close(self):
        for worker, (parent_pipe, child_pipe)in zip(self.workers, self.pipes):
            parent_pipe.send(('close', ""))
            parent_pipe.close()
            child_pipe.close()
            worker.join()


if __name__ == "__main__":
    from train_hw4 import main
    main()
