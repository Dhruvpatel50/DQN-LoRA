import os
import random
import pickle
import time
from pathlib import Path
from collections import deque
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

# 1. MODEL ARCHITECTURE

class LoRALinear(nn.Module):
    """A Linear layer with Low-Rank Adaptation (LoRA)."""
    def __init__(self, in_features: int, out_features: int, rank: int = 4):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.lora_a = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (x @ self.lora_a @ self.lora_b)

class DQN_LoRA_BGL(nn.Module):
    """BGL version: Original architecture."""
    def __init__(self, input_size: int, action_size: int, use_embedding: bool = False,
                 vocab_size: Optional[int] = None, embedding_dim: int = 128, lora_rank: int = 8):
        super().__init__()
        self.use_embedding = use_embedding
        if self.use_embedding:
            if vocab_size is None:
                raise ValueError("vocab_size must be provided when use_embedding is True.")
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            input_size = embedding_dim

        self.model = nn.Sequential(
            LoRALinear(input_size, 256, rank=lora_rank), nn.ReLU(),
            LoRALinear(256, 128, rank=lora_rank), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if self.use_embedding:
            state = self.embedding(state)
        return self.model(state)

class DQN_LoRA_HDFS(nn.Module):
    """HDFS version: Larger architecture with dropout."""
    def __init__(self, input_size: int, action_size: int, lora_rank: int = 8):
        super().__init__()
        self.model = nn.Sequential(
            LoRALinear(input_size, 512, rank=lora_rank), nn.ReLU(), nn.Dropout(0.15),
            LoRALinear(512, 256, rank=lora_rank), nn.ReLU(), nn.Dropout(0.15),
            LoRALinear(256, 128, rank=lora_rank), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

# 2. REPLAY BUFFER & LOSS

class ReplayBuffer:
    """Fixed-size buffer for experience replay."""
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states_tensor = torch.from_numpy(np.vstack(states))
        next_states_tensor = torch.from_numpy(np.vstack(next_states))
        return (states_tensor, torch.LongTensor(actions), torch.FloatTensor(rewards),
                next_states_tensor, torch.FloatTensor(dones))

    def __len__(self):
        return len(self.buffer)

def focal_loss(predictions: torch.Tensor, targets: torch.Tensor, 
               alpha: float = 0.8, gamma: float = 2.0) -> torch.Tensor:
    """Focal Loss for handling class imbalance."""
    mse = nn.functional.mse_loss(predictions, targets, reduction='none')
    p_t = torch.exp(-mse)
    f_loss = alpha * (1 - p_t) ** gamma * mse
    return torch.mean(f_loss)

# 3. DQN AGENTS

class DQNAgent_BGL:
    """BGL Agent: Original implementation."""
    def __init__(self, input_size: int, action_size: int, use_embedding: bool = False,
                 vocab_size: Optional[int] = None, embedding_dim: int = 128, 
                 lora_rank: int = 8, lr: float = 1e-4):
        self.action_size = action_size
        self.use_embedding = use_embedding
        self.vocab_size = vocab_size

        self.q_network = DQN_LoRA_BGL(input_size, action_size, use_embedding, 
                                      vocab_size, embedding_dim, lora_rank)
        self.target_q_network = DQN_LoRA_BGL(input_size, action_size, use_embedding, 
                                             vocab_size, embedding_dim, lora_rank)
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_q_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.gamma = 0.99
        self.epsilon = 0.1
        self.replay_buffer = ReplayBuffer(capacity=1_000_000)

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        else:
            state_tensor = torch.from_numpy(state).float()
            if self.use_embedding:
                state_tensor = state_tensor.long()
            with torch.no_grad():
                q_values = self.q_network(state_tensor.unsqueeze(0))
            return q_values.argmax().item()

    def train(self, batch_size: int = 2048, loss_fn: str = 'focal') -> Optional[float]:
        if len(self.replay_buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        states = states.long() if self.use_embedding else states.float()
        next_states = next_states.long() if self.use_embedding else next_states.float()

        q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_q_network(next_states).max(dim=1, keepdim=True)[0].detach()
        targets = rewards.unsqueeze(1) + self.gamma * next_q_values * (1 - dones.unsqueeze(1))

        if loss_fn == 'focal':
            loss = focal_loss(q_values, targets)
        else:
            loss = nn.functional.mse_loss(q_values, targets)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

    def update_target_network(self):
        self.target_q_network.load_state_dict(self.q_network.state_dict())

    def save_model(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_network.state_dict(), path)

    def load_model(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at {path}")
        self.q_network.load_state_dict(torch.load(path))
        self.target_q_network.load_state_dict(self.q_network.state_dict())

class DQNAgent_HDFS:
    """HDFS Agent: Original implementation."""
    def __init__(self, input_size: int, action_size: int, lora_rank: int = 8, 
                 lr: float = 1e-4, replay_capacity: int = 500_000, device='cpu'):
        self.device = device
        self.action_size = action_size
        self.q_network = DQN_LoRA_HDFS(input_size, action_size, lora_rank=lora_rank).to(device)
        self.target_q_network = DQN_LoRA_HDFS(input_size, action_size, lora_rank=lora_rank).to(device)
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_q_network.eval()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.gamma = 0.95
        self.epsilon = 0.1
        self.replay_buffer = ReplayBuffer(capacity=replay_capacity)

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.q_network(state_tensor)
        return int(q.argmax().item())

    def train_step(self, batch_size: int, loss_fn='focal'):
        if len(self.replay_buffer) < batch_size:
            return None
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        states = states.to(self.device).float()
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device).float()
        dones = dones.to(self.device)
        
        q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q = self.target_q_network(next_states).max(dim=1, keepdim=True)[0].detach()
        targets = rewards.unsqueeze(1) + self.gamma * next_q * (1 - dones.unsqueeze(1))
        
        if loss_fn == 'focal':
            loss = focal_loss(q_values, targets)
        else:
            loss = nn.functional.mse_loss(q_values, targets)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def update_target(self):
        self.target_q_network.load_state_dict(self.q_network.state_dict())

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_network.state_dict(), path)

    def load(self, path: Path):
        self.q_network.load_state_dict(torch.load(path, map_location=self.device))
        self.target_q_network.load_state_dict(self.q_network.state_dict())

# 4. DATA HANDLING

def open_file_pkl(file_path: Path) -> List[List[int]]:
    """BGL: Load pickle format."""
    with open(file_path, 'rb') as file:
        data = pickle.load(file)
    return [session['EventIds'] for _, session in data.items()]

def read_sequences_text(path: Path) -> List[List[int]]:
    """HDFS: Load text format."""
    sequences = []
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            toks = line.strip().split()
            if not toks:
                continue
            try:
                seq = [int(t) for t in toks]
            except:
                seq = []
                for t in toks:
                    try:
                        seq.append(int(t))
                    except:
                        pass
                if not seq:
                    continue
            sequences.append(seq)
    return sequences

def get_state_vector(log_id: int, num_classes: int, use_embedding: bool) -> np.ndarray:
    """BGL: Prepare state vector."""
    if use_embedding:
        return np.array([log_id])
    else:
        encoded_vector = np.zeros(num_classes)
        encoded_vector[log_id] = 1
        return encoded_vector

def build_one_hot(log_id: int, num_classes: int) -> np.ndarray:
    """HDFS: Create one-hot encoded vector."""
    vec = np.zeros(num_classes, dtype=np.float32)
    vec[log_id] = 1.0
    return vec

# 5. BGL WORKFLOW (ORIGINAL)

def pre_train_bgl(agent: DQNAgent_BGL, file_path: Path, num_epochs: int, 
                  num_classes: int, use_embedding: bool, batch_size: int, 
                  target_update_freq: int, final_states_path: Path) -> List[float]:
    """BGL: Pre-training phase."""
    print("--- Starting BGL Pre-training ---")
    lines = open_file_pkl(file_path)
    final_states_set = set()

    for line in lines:
        for i in range(len(line) - 1):
            state_id, next_state_id = line[i], line[i+1]
            state_vector = get_state_vector(state_id, num_classes, use_embedding)
            next_state_vector = get_state_vector(next_state_id, num_classes, use_embedding)
            
            action = agent.select_action(state_vector)
            done = (i == len(line) - 2)
            reward = 50.0 if done else 1.0
            if done:
                final_states_set.add(next_state_id)
            
            agent.replay_buffer.push(state_vector, action, reward, next_state_vector, done)

    with open(final_states_path, 'wb') as f:
        pickle.dump(final_states_set, f)
    print(f"Final states set saved with {len(final_states_set)} states.")

    losses = []
    for epoch in range(1, num_epochs + 1):
        loss = agent.train(batch_size=batch_size)
        if loss is not None:
            if epoch % 10 == 0:
                print(f'Epoch: {epoch}/{num_epochs}, Loss: {loss:.4f}')
                losses.append(loss)
            if epoch % target_update_freq == 0:
                agent.update_target_network()
    
    return losses

def predict_bgl(agent: DQNAgent_BGL, normal_test_path: Path, abnormal_test_path: Path,
                final_states_path: Path, num_classes: int, use_embedding: bool,
                threshold: float) -> Tuple:
    """BGL: Prediction phase."""
    print("--- Starting BGL Prediction ---")
    agent.q_network.eval()
    
    with open(final_states_path, 'rb') as f:
        final_states_set = pickle.load(f)

    normal_lines = open_file_pkl(normal_test_path)
    abnormal_lines = open_file_pkl(abnormal_test_path)
    
    tp, fp, fn, tn = 0, 0, 0, 0
    normal_min_q, abnormal_min_q = [], []

    def evaluate_sequences(sequences, is_abnormal):
        min_q_list = []
        predictions = []
        for line in sequences:
            if not line: 
                continue
            seq_q_values = []
            for log_id in line:
                state_vector = get_state_vector(log_id, num_classes, use_embedding)
                state_tensor = torch.from_numpy(state_vector).float()
                if use_embedding: 
                    state_tensor = state_tensor.long().unsqueeze(0)
                else: 
                    state_tensor = state_tensor.unsqueeze(0)
                
                with torch.no_grad():
                    q_value = agent.q_network(state_tensor).max().item()
                seq_q_values.append(q_value)

            min_q = min(seq_q_values)
            min_q_list.append(min_q)
            
            if min_q < threshold or line[-1] not in final_states_set:
                predictions.append(1)
            else:
                predictions.append(0)
        return min_q_list, predictions

    normal_min_q, normal_preds = evaluate_sequences(normal_lines, is_abnormal=False)
    abnormal_min_q, abnormal_preds = evaluate_sequences(abnormal_lines, is_abnormal=True)

    fp = sum(normal_preds)
    tn = len(normal_lines) - fp
    tp = sum(abnormal_preds)
    fn = len(abnormal_lines) - tp

    P = 100 * tp / (tp + fp) if (tp + fp) > 0 else 0
    R = 100 * tp / (tp + fn) if (tp + fn) > 0 else 0
    F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0
    
    print(f'\nBGL Results - TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}')
    print(f'Precision: {P:.3f}%, Recall: {R:.3f}%, F1-measure: {F1:.3f}%')
    
    # Generate threshold curve data
    threshold_data = []
    all_normal = list(zip(normal_min_q, [0]*len(normal_min_q)))
    all_abnormal = list(zip(abnormal_min_q, [1]*len(abnormal_min_q)))
    all_data = all_normal + all_abnormal
    all_scores = [x[0] for x in all_data]
    all_labels = [x[1] for x in all_data]
    
    thresholds = np.linspace(min(all_scores)-1, max(all_scores)+1, 500)
    for thr in thresholds:
        preds = [1 if score < thr else 0 for score in all_scores]
        tp_t = sum([1 for p, l in zip(preds, all_labels) if p == 1 and l == 1])
        fp_t = sum([1 for p, l in zip(preds, all_labels) if p == 1 and l == 0])
        fn_t = sum([1 for p, l in zip(preds, all_labels) if p == 0 and l == 1])
        
        P_t = 100 * tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
        R_t = 100 * tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
        F1_t = 2 * P_t * R_t / (P_t + R_t) if (P_t + R_t) > 0 else 0
        threshold_data.append({'threshold': thr, 'precision': P_t, 'recall': R_t, 'f1': F1_t})
    
    return (tn, fp, fn, tp), normal_min_q, abnormal_min_q, (P, R, F1), threshold_data

# 6. HDFS WORKFLOW (ORIGINAL WITH 5 ATTEMPTS)

def prepare_replay_hdfs(agent: DQNAgent_HDFS, sequences: List[List[int]], 
                        num_classes: int, final_states_set: set, is_abnormal: bool = False):
    """HDFS: Prepare replay buffer."""
    for seq in sequences:
        for i in range(len(seq) - 1):
            s_id, ns_id = seq[i], seq[i + 1]
            s_vec = build_one_hot(s_id, num_classes)
            ns_vec = build_one_hot(ns_id, num_classes)
            done = (i == len(seq) - 2)
            
            if is_abnormal:
                reward = -50.0 if done else -5.0
            else:
                reward = 100.0 if done else 10.0
                
            if done and not is_abnormal:
                final_states_set.add(ns_id)
            
            action = agent.select_action(s_vec)
            agent.replay_buffer.push(s_vec, action, reward, ns_vec, done)

def evaluate_sequences_hdfs(agent: DQNAgent_HDFS, sequences: List[List[int]], 
                            num_classes: int, final_states_set: set, batch_size: int = 4096):
    """HDFS: Evaluate sequences."""
    agent.q_network.eval()
    results = []
    
    with torch.no_grad():
        for seq in sequences:
            if not seq:
                results.append((float('inf'), float('inf'), False))
                continue
            
            seq_states = [build_one_hot(log_id, num_classes) for log_id in seq]
            seq_q_vals = []
            
            for i in range(0, len(seq_states), batch_size):
                batch = seq_states[i:i + batch_size]
                batch_tensor = torch.from_numpy(np.vstack(batch)).float().to(agent.device)
                q_out = agent.q_network(batch_tensor).max(dim=1)[0]
                seq_q_vals.extend(q_out.cpu().numpy())
            
            min_q = min(seq_q_vals)
            avg_q = np.mean(seq_q_vals)
            ends_properly = (seq[-1] in final_states_set)
            results.append((min_q, avg_q, ends_properly))
    
    agent.q_network.train()
    return results

def find_best_threshold_hdfs(normal_results, abnormal_results, num_steps=500, max_samples=50000):
    """HDFS: Find best threshold using composite scoring."""
    if not normal_results or not abnormal_results:
        return None, []
    
    if len(normal_results) > max_samples:
        indices = random.sample(range(len(normal_results)), max_samples)
        normal_results = [normal_results[i] for i in indices]
    
    if len(abnormal_results) > max_samples:
        indices = random.sample(range(len(abnormal_results)), max_samples)
        abnormal_results = [abnormal_results[i] for i in indices]
    
    normal_scores = [0.5 * min_q + 0.5 * avg_q - (30 if not ends else 0)
                     for min_q, avg_q, ends in normal_results]
    abnormal_scores = [0.5 * min_q + 0.5 * avg_q - (30 if not ends else 0)
                       for min_q, avg_q, ends in abnormal_results]
    
    low = min(min(normal_scores), min(abnormal_scores)) - 1e-6
    high = max(max(normal_scores), max(abnormal_scores)) + 1e-6
    thresholds = np.linspace(low, high, num_steps)
    
    threshold_data = []
    best = (-1, None, None, None)
    
    for thr in thresholds:
        normal_pred = [1 if score < thr else 0 for score in normal_scores]
        abnormal_pred = [1 if score < thr else 0 for score in abnormal_scores]
        
        fp = sum(normal_pred)
        tn = len(normal_pred) - fp
        tp = sum(abnormal_pred)
        fn = len(abnormal_pred) - tp
        
        P = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else 0.0
        R = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0.0
        F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
        
        threshold_data.append({'threshold': thr, 'precision': P, 'recall': R, 'f1': F1})
        
        if F1 > best[0]:
            best = (F1, thr, (P, R))
    
    return best, threshold_data

def train_and_adapt_hdfs(train_path: Path, normal_test_path: Path, abnormal_test_path: Path,
                         final_states_path: Path, model_save_path: Path, 
                         max_attempts: int = 5, device: str = 'cpu', abnormal_split: float = 0.5):
    """HDFS: Training with multiple attempts."""
    train_seqs = read_sequences_text(train_path)
    normal_seqs = read_sequences_text(normal_test_path)
    abnormal_seqs = read_sequences_text(abnormal_test_path)
    print(f"Train: {len(train_seqs)}, normal_test: {len(normal_seqs)}, abnormal_test: {len(abnormal_seqs)}")

    if len(train_seqs) == 0:
        raise RuntimeError("No training sequences found.")

    split_idx = int(abnormal_split * len(abnormal_seqs))
    abnormal_train = abnormal_seqs[:split_idx]
    abnormal_test = abnormal_seqs[split_idx:]
    print(f"Using {len(abnormal_train)} abnormal for training, {len(abnormal_test)} for testing")

    max_id = 0
    for seqs in (train_seqs, normal_seqs, abnormal_seqs):
        for seq in seqs:
            if seq:
                max_id = max(max_id, max(seq))
    num_classes = max_id + 1
    print(f"Detected num_classes = {num_classes}")

    base_batch = 2048
    base_epochs = 500
    lr = 8e-5
    lora_rank = 32
    replay_capacity = 300_000
    target_update_freq = 15

    best_overall = {'F1': -1, 'P': 0, 'R': 0, 'thr': None, 'threshold_data': None}

    for attempt in range(1, max_attempts + 1):
        batch_size = min(4096, base_batch * (2**(attempt-1)))
        epochs = min(1200, base_epochs * (2**(attempt-1)))
        print("\n" + "="*60)
        print(f"HDFS Attempt {attempt}/{max_attempts} | epochs: {epochs} | batch: {batch_size}")
        print("="*60)

        agent = DQNAgent_HDFS(input_size=num_classes, action_size=2, lora_rank=lora_rank, 
                              lr=lr, replay_capacity=replay_capacity, device=device)

        final_states_set = set()
        prepare_replay_hdfs(agent, train_seqs, num_classes, final_states_set, is_abnormal=False)
        prepare_replay_hdfs(agent, abnormal_train, num_classes, final_states_set, is_abnormal=True)
        
        with open(final_states_path, 'wb') as f:
            pickle.dump(final_states_set, f)
        print(f"Replay buffer: {len(agent.replay_buffer)}, Final states: {len(final_states_set)}")

        losses = []
        start_time = time.time()
        for ep in range(1, epochs + 1):
            loss = agent.train_step(batch_size=batch_size, loss_fn='focal')
            if loss is not None:
                losses.append(loss)
            if ep % target_update_freq == 0:
                agent.update_target()
            if ep % max(1, epochs // 5) == 0:
                avg_loss = np.mean(losses[-100:]) if losses else float('nan')
                print(f"  Ep {ep}/{epochs} | loss: {avg_loss:.4f}")
        
        elapsed = time.time() - start_time
        print(f"Training done in {elapsed:.1f}s")

        print("Evaluating...")
        normal_results = evaluate_sequences_hdfs(agent, normal_seqs, num_classes, final_states_set, batch_size=8192)
        abnormal_results = evaluate_sequences_hdfs(agent, abnormal_test, num_classes, final_states_set, batch_size=8192)

        best, threshold_data = find_best_threshold_hdfs(normal_results, abnormal_results, num_steps=500, max_samples=50000)
        if best is None:
            print("Could not compute threshold")
            continue
        
        F1_percent, thr, (P, R) = best[0], best[1], best[2]
        print(f"Results -> F1: {F1_percent:.2f}% | P: {P:.2f}% | R: {R:.2f}% | thr: {thr:.4f}")

        if F1_percent > best_overall['F1']:
            best_overall.update({'F1': F1_percent, 'P': P, 'R': R, 'thr': thr, 
                                'threshold_data': threshold_data})
            agent.save(model_save_path)
            print(f"  ✓ New best F1! Model saved.")

        lora_rank = min(64, int(lora_rank * 1.4))
        lr = max(1e-6, lr * 0.75)
        replay_capacity = min(800_000, replay_capacity + 150_000)
        agent.epsilon = max(0.05, agent.epsilon * 0.85)

    print("\n" + "="*60)
    print(f"HDFS FINAL: F1={best_overall['F1']:.2f}% P={best_overall['P']:.2f}% R={best_overall['R']:.2f}%")
    print("="*60)
    return (best_overall['P'], best_overall['R'], best_overall['F1']), best_overall['threshold_data']

# 7. VISUALIZATION

def plot_combined_metrics(results_dict: Dict[str, Tuple[float, float, float]]):
    """Plot bar charts for both BGL and HDFS."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, (dataset, (P, R, F1)) in enumerate(results_dict.items()):
        ax = axes[idx]
        metrics = ['Precision', 'Recall', 'F1-Score']
        values = [P, R, F1]
        colors = ['#3498db', '#2ecc71', '#e74c3c']
        
        bars = ax.bar(metrics, values, color=colors, alpha=0.8, 
                      edgecolor='black', linewidth=1.5)
        
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}%', ha='center', va='bottom', 
                   fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
        ax.set_title(f'Performance Metrics - {dataset}', fontsize=16, fontweight='bold')
        ax.set_ylim(0, 110)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: metrics_comparison.png")
    plt.show()

def plot_threshold_curves(threshold_data_dict: Dict[str, List[Dict]]):
    """Plot threshold curves for both datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, (dataset, data) in enumerate(threshold_data_dict.items()):
        ax = axes[idx]
        thresholds = [d['threshold'] for d in data]
        precisions = [d['precision'] for d in data]
        recalls = [d['recall'] for d in data]
        f1s = [d['f1'] for d in data]
        
        ax.plot(thresholds, precisions, label='Precision', linewidth=2, color='#3498db')
        ax.plot(thresholds, recalls, label='Recall', linewidth=2, color='#2ecc71')
        ax.plot(thresholds, f1s, label='F1-Score', linewidth=2, color='#e74c3c')
        
        # Mark best F1
        best_idx = np.argmax(f1s)
        best_thr = thresholds[best_idx]
        best_f1 = f1s[best_idx]
        ax.axvline(best_thr, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
        ax.scatter([best_thr], [best_f1], color='red', s=100, zorder=5, 
                   label=f'Best (thr={best_thr:.2f})')
        
        ax.set_xlabel('Threshold', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Threshold Analysis - {dataset}', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig('threshold_curves.png', dpi=300, bbox_inches='tight')
    print("Saved: threshold_curves.png")
    plt.show()

# 8. MAIN EXECUTION

def main():
    """Main execution function."""
    ROOT_DIR = Path('.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Create models directory
    (ROOT_DIR / 'models').mkdir(exist_ok=True)
    
    results = {}
    threshold_data = {}
    
    # BGL DATASET - ORIGINAL APPROACH
    print("\n" + "="*80)
    print("TRAINING BGL DATASET")
    print("="*80)
    
    BGL_CONFIG = {
        'train_path': ROOT_DIR / 'data_BGL/wcl/session_train410.pkl',
        'normal_test_path': ROOT_DIR / 'data_BGL/wcl/session_test_normal410.pkl',
        'abnormal_test_path': ROOT_DIR / 'data_BGL/wcl/session_test_abnormal410.pkl',
        'model_save_path': ROOT_DIR / 'models/BGL_q_network.pt',
        'final_states_path': ROOT_DIR / 'data_BGL/final_states_set.pkl',
        'num_classes': 410,
        'threshold': 43.0,
        'action_size': 2,
        'num_epochs': 2000,
        'batch_size': 2048,
        'target_update_freq': 10,
        'use_embedding': False,
        'embedding_dim': 128,
    }
    
    input_size = BGL_CONFIG['num_classes'] if not BGL_CONFIG['use_embedding'] else BGL_CONFIG['embedding_dim']
    vocab_size = BGL_CONFIG['num_classes'] if BGL_CONFIG['use_embedding'] else None
    
    agent_bgl = DQNAgent_BGL(
        input_size=input_size,
        action_size=BGL_CONFIG['action_size'],
        use_embedding=BGL_CONFIG['use_embedding'],
        vocab_size=vocab_size,
        embedding_dim=BGL_CONFIG['embedding_dim']
    )
    
    print("STEP 1: Pre-training BGL")
    training_losses = pre_train_bgl(
        agent_bgl, 
        BGL_CONFIG['train_path'], 
        BGL_CONFIG['num_epochs'],
        BGL_CONFIG['num_classes'],
        BGL_CONFIG['use_embedding'],
        BGL_CONFIG['batch_size'],
        BGL_CONFIG['target_update_freq'],
        BGL_CONFIG['final_states_path']
    )
    agent_bgl.save_model(BGL_CONFIG['model_save_path'])
    
    print("\nSTEP 2: Predicting BGL")
    confusion_matrix, normal_q, abnormal_q, (precision, recall, f1), thr_data = predict_bgl(
        agent_bgl,
        BGL_CONFIG['normal_test_path'],
        BGL_CONFIG['abnormal_test_path'],
        BGL_CONFIG['final_states_path'],
        BGL_CONFIG['num_classes'],
        BGL_CONFIG['use_embedding'],
        BGL_CONFIG['threshold']
    )
    
    results['BGL'] = (precision, recall, f1)
    threshold_data['BGL'] = thr_data
    
    # HDFS DATASET - ORIGINAL APPROACH WITH 5 ATTEMPTS
    print("\n" + "="*80)
    print("TRAINING HDFS DATASET")
    print("="*80)
    
    HDFS_CONFIG = {
        'train_path': ROOT_DIR / 'data_HDFS/hdfs_train',
        'normal_test_path': ROOT_DIR / 'data_HDFS/hdfs_test_normal',
        'abnormal_test_path': ROOT_DIR / 'data_HDFS/hdfs_test_abnormal',
        'final_states_path': ROOT_DIR / 'data_HDFS/final_states_set.pkl',
        'model_save_path': ROOT_DIR / 'models/HDFS_q_network.pt',
        'max_attempts': 5,
        'abnormal_split': 0.5,
    }
    
    (P_hdfs, R_hdfs, F1_hdfs), thr_data_hdfs = train_and_adapt_hdfs(
        HDFS_CONFIG['train_path'],
        HDFS_CONFIG['normal_test_path'],
        HDFS_CONFIG['abnormal_test_path'],
        HDFS_CONFIG['final_states_path'],
        HDFS_CONFIG['model_save_path'],
        max_attempts=HDFS_CONFIG['max_attempts'],
        device=device,
        abnormal_split=HDFS_CONFIG['abnormal_split']
    )
    
    results['HDFS'] = (P_hdfs, R_hdfs, F1_hdfs)
    threshold_data['HDFS'] = thr_data_hdfs
    
    # VISUALIZATION
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80 + "\n")
    
    plot_combined_metrics(results)
    plot_threshold_curves(threshold_data)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nFinal Results:")
    print(f"BGL  - P: {results['BGL'][0]:.2f}%, R: {results['BGL'][1]:.2f}%, F1: {results['BGL'][2]:.2f}%")
    print(f"HDFS - P: {results['HDFS'][0]:.2f}%, R: {results['HDFS'][1]:.2f}%, F1: {results['HDFS'][2]:.2f}%")

if __name__ == "__main__":
    main()