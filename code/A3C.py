
import torch
import torch.nn as nn
from utils import v_wrap, set_init, push_and_pull, record
import torch.nn.functional as F
import torch.multiprocessing as mp
from shared_adam import SharedAdam
import gymnasium as gym
import os
import numpy as np
import random
os.environ["OMP_NUM_THREADS"] = "1"

UPDATE_GLOBAL_ITER = 50
GAMMA = 0.99
MAX_EP = 8000
MAX_EP_STEP = 200

import  pandas  as pd
df=pd.read_excel('../data/Price_CAISO.xlsx')
from scipy.io import loadmat 
m = loadmat("../data/testingdata.mat")
import numpy as np
out1=np.concatenate((m['out1'],m['out1']),axis=1)
for i in range(5):
    out1=np.concatenate((out1,m['out1']),axis=1)
    out2=np.concatenate((m['out2'],m['out2']),axis=1)
for i in range(5):
    out2=np.concatenate((out2,m['out2']),axis=1)
out3=np.concatenate((m['out3'],m['out3']),axis=1)
for i in range(5):
    out3=np.concatenate((out3,m['out3']),axis=1)
out1=out1.squeeze().astype('int')
out2=out2.squeeze().astype('int')
out3=out3.squeeze().astype('int')
mixed_price=df['Unnamed: 4'].values
ISO_eprice=np.zeros((4000,1))
for i in range(1,1001):
    if mixed_price[9*i-6]>1 and mixed_price[9*i-6]<100:
        ISO_eprice[15*i-14:15*i]=mixed_price[9*i-6]
    elif mixed_price[9*i-6]<100:
        ISO_eprice[15*i-14:15*i]=1
    else:
        ISO_eprice[15*i-14:15*i]=100
import operator
beta1=[-1,-4,-25]
beta2=[6,15,100]
deadline=[6,24,144] #Unit: 5
theta1=0.1
theta2=0.9


max_charging_rate=5 #Unit: 20 KWh
price_upper_bound=int(np.max([-beta2[0]/beta1[0],-beta2[1]/beta1[1],-beta2[2]/beta1[2]]))
#print(price_upper_bound)
N_A=max_charging_rate+price_upper_bound
N_S=8
PENALTY_PER_UNIT=120.0 # > max ISO_eprice (100) to enforce deadline fulfillment (1c)
ISO_eprice=ISO_eprice.astype('float64')
eprice_mean=np.mean(ISO_eprice)

def env(action,residual_demand,iternum,return_info=False):
    if action[1]>residual_demand.shape[0]:
        action[1]=residual_demand.shape[0]

    ##########################Charging Station Start to Charge##########################################
    if residual_demand.shape[0]>0.5:
        # Least Laxity First (LLF): smallest (remaining_time - remaining_demand) charged first
        least=residual_demand[:,1]-residual_demand[:,0]
        order=[operator.itemgetter(0)(t)-1 for t in sorted(enumerate(least,1), key=operator.itemgetter(1), reverse=False)]
        residual_demand[order[:action[1]],0]=residual_demand[order[:action[1]],0]-1

        residual_demand[:,1]=residual_demand[:,1]-1
    ######################EV Admission##############################################################
    reward=0
    for i in range(out1[iternum]):
        dem=beta1[0]*action[0]+beta2[0]
        if dem>0:
            reward+=dem*action[0]
            residual_demand=demand_update(residual_demand,np.array([dem,deadline[0]]).reshape((1,2)))
    for i in range(out2[iternum]):
        dem=beta1[1]*action[0]+beta2[1]
        if dem>0:
            reward+=dem*action[0]
            residual_demand=demand_update(residual_demand,np.array([dem,deadline[1]]).reshape((1,2)))
    for i in range(out3[iternum]):
        dem=beta1[2]*action[0]+beta2[2]
        if dem>0:
            reward+=dem*action[0]
            residual_demand=demand_update(residual_demand,np.array([dem,deadline[2]]).reshape((1,2)))
    
    if residual_demand.shape[0]<0.5:
        s_empty = torch.tensor([0, float(action[1]), 0, 0, float(ISO_eprice[iternum+1].item() / eprice_mean), int(out1[iternum+1]), int(out2[iternum+1]), int(out3[iternum+1])], dtype=torch.float32)
        if return_info:
            return reward, residual_demand, s_empty, {"completed": 0, "violated": 0, "unfulfilled_demand": 0.0}
        return reward, residual_demand, s_empty
    #######################Departure#################################################################
    residual_demand_=[]
    completed_evs=0
    violated_evs=0
    unfulfilled_demand=0.0
    for i in range(residual_demand.shape[0]):
        if residual_demand[i,1]>0.5 and residual_demand[i,0]>0.5:
            residual_demand_.append(residual_demand[i,:])
        elif residual_demand[i,0]<=0.5:
            completed_evs+=1
        else:
            violated_evs+=1
            unfulfilled_demand+=float(residual_demand[i,0])
    residual_demand=np.array(residual_demand_)
    ######################Calculate Reward and Features##############################################
    f1=reward
    f2=action[1]
    penalty=PENALTY_PER_UNIT*unfulfilled_demand
    reward_output=reward-action[1]*ISO_eprice[iternum]-penalty
    f3=0
    f4=0
    for i in range(residual_demand.shape[0]):
        f3=f3-residual_demand[i,0]*(np.max(residual_demand[:,1])-residual_demand[i,1])*theta1
        f4=f4-residual_demand[i,0]*np.power(theta2,residual_demand[i,1])
    next_s = torch.tensor([float(f1 / 20.0), float(f2), float(max(f3 / 100.0, -20.0)), float(max(f4 / 100.0, -20.0)), float(ISO_eprice[iternum+1].item() / eprice_mean), int(out1[iternum+1]), int(out2[iternum+1]), int(out3[iternum+1])], dtype=torch.float32)
    if return_info:
        return reward_output, residual_demand, next_s, {"completed": completed_evs, "violated": violated_evs, "unfulfilled_demand": unfulfilled_demand}
    return reward_output, residual_demand, next_s

def demand_update(current,new):
    #print(residual_demand)
    if current.shape[0]<0.5:
        output=new
    else:
        output=np.concatenate((current,new),axis=0)
    return output



class Net(nn.Module):
    def __init__(self, s_dim, a_dim):
        super(Net, self).__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.pi1 = nn.Linear(s_dim, 128)
        self.pi2 = nn.Linear(128, a_dim)
        self.v1 = nn.Linear(s_dim, 128)
        self.v2 = nn.Linear(128, 1)
        set_init([self.pi1, self.pi2, self.v1, self.v2])
        self.distribution = torch.distributions.Categorical

        #torch.nn.init.xavier_uniform_(self.pi1)
        #torch.nn.init.xavier_uniform_(self.pi2)
        #torch.nn.init.xavier_uniform_(self.v1)
        #torch.nn.init.xavier_uniform_(self.v2)

    def forward(self, x):
        #print(x.shape)
        pi1 = torch.tanh(self.pi1(x))
        logits = self.pi2(pi1)
        v1 = torch.tanh(self.v1(x))
        values = self.v2(v1)
        return logits, values

    def choose_action(self, s):
        self.eval()
        logits, _ = self.forward(s)
        prob_rate = F.softmax(logits[0][0][:max_charging_rate], dim=-1)
        prob_price = F.softmax(logits[0][0][max_charging_rate:], dim=-1)
        m_rate = self.distribution(prob_rate)
        m_price = self.distribution(prob_price)
        a_price = m_price.sample().item()
        a_rate = m_rate.sample().item()
        return np.array([a_price, a_rate], dtype=np.int64)

    def loss_func(self, s, a, v_t):
        self.train()
        logits, values = self.forward(s)
        td = (v_t - values).squeeze(-1)
        c_loss = td.pow(2)

        prob_rate = F.softmax(logits[:, :max_charging_rate], dim=-1)
        prob_price = F.softmax(logits[:, max_charging_rate:], dim=-1)
        m_rate = self.distribution(prob_rate)
        m_price = self.distribution(prob_price)

        log_prob = m_price.log_prob(a[:, 0]) + m_rate.log_prob(a[:, 1])
        entropy = m_price.entropy() + m_rate.entropy()
        exp_v = log_prob * td.detach()
        a_loss = -(exp_v + 0.05 * entropy)
        total_loss = (c_loss + a_loss).mean()
        return total_loss


class Worker(mp.Process):
    def __init__(self, gnet, opt, global_ep, global_ep_r, res_queue, name):
        super(Worker, self).__init__()
        self.name = 'w%02i' % name
        self.g_ep, self.g_ep_r, self.res_queue = global_ep, global_ep_r, res_queue
        self.gnet, self.opt = gnet, opt
        self.lnet = Net(N_S, N_A)           # local network
        self.env = env

    def run(self):
        total_step = 1
        while self.g_ep.value < MAX_EP:
            ################################
            #       Initial State          #
            ################################
            a=np.array([100,0])
            s=torch.tensor([0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]).reshape((1,N_S)).unsqueeze(0)
            real_state=np.array([])
            #########################
            buffer_s, buffer_a, buffer_r = [], [], []
            ep_r = 0.
            for t in range(MAX_EP_STEP):
                a = self.lnet.choose_action(s)
                r, real_state_, s_= self.env(a.copy(),real_state,t)
                r=np.expand_dims(np.expand_dims(r, 0), 0)
                s_=s_.reshape((1,N_S)).unsqueeze(0).float()
                ep_r += r
                buffer_a.append(np.array(a))
                buffer_s.append(s.squeeze().numpy())
                buffer_r.append(r.squeeze() * 1e-3)
                done=False
                if t == MAX_EP_STEP - 1:
                    done = True
                if total_step % UPDATE_GLOBAL_ITER == 0 or done:  # update global and assign to local net
                    # sync
                    push_and_pull(self.opt, self.lnet, self.gnet, done, s_, buffer_s, buffer_a, buffer_r, GAMMA)
                    buffer_s, buffer_a, buffer_r = [], [], []
                    
                    if done:  # done and print information
                        record(self.g_ep, self.g_ep_r, ep_r, self.res_queue, self.name)
                        break
                s = s_
                real_state=real_state_
                total_step += 1
        self.res_queue.put(None)


if __name__ == "__main__":
    mp.freeze_support()         # Required on Windows to prevent infinite process spawning
    os.makedirs('../results', exist_ok=True)
    gnet = Net(N_S, N_A)        # global network
    latest_ckpt = '../results/latest_model.pth'
    best_ckpt = '../results/best_model.pth'
    if os.path.exists(latest_ckpt):
        gnet.load_state_dict(torch.load(latest_ckpt, weights_only=True))
        print(f"Resumed weights from {latest_ckpt}")
    gnet.share_memory()         # share the global parameters in multiprocessing
    opt = SharedAdam(gnet.parameters(), lr=3e-4, betas=(0.92, 0.999))      # global optimizer
    global_ep, global_ep_r, res_queue = mp.Value('i', 0), mp.Value('d', 0.), mp.Queue()

    # unparallel training
    #workers = [Worker(gnet, opt, global_ep, global_ep_r, res_queue, i) for i in range(1)]
    # parallel training
    workers = [Worker(gnet, opt, global_ep, global_ep_r, res_queue, i) for i in range(mp.cpu_count())]
    [w.start() for w in workers]
    res = []                    # record episode reward to plot
    best_r = -float('inf')
    MIN_WARMUP_EP = 1000        # skip early drop/noise before tracking best model & convergence
    CONVERGENCE_WINDOW = 200    # check stability across last 200 episodes
    CONVERGENCE_THRESHOLD = 0.005  # max-min spread < 0.5% of mean reward
    while True:
        r = res_queue.get()
        if r is not None:
            res.append(r)
            # --- Best model checkpointing (after warmup) ---
            if len(res) >= MIN_WARMUP_EP and r > best_r:
                best_r = r
                torch.save(gnet.state_dict(), best_ckpt)
            if len(res) % 500 == 0:
                torch.save(gnet.state_dict(), latest_ckpt)
                print(f"💾 Saved checkpoint at episode {len(res)} (best Ep_r: {best_r:.1f})")
            # --- Convergence check (after warmup, using full window spread) ---
            if len(res) >= MIN_WARMUP_EP + CONVERGENCE_WINDOW:
                recent = res[-CONVERGENCE_WINDOW:]
                spread = (max(recent) - min(recent)) / (abs(np.mean(recent)) + 1e-9)
                if spread < CONVERGENCE_THRESHOLD:
                    print(f"\n✅ Converged at episode {len(res)}! "
                          f"Reward stable at ~{recent[-1]:.1f} (spread={spread*100:.3f}%)")
                    with global_ep.get_lock():
                        global_ep.value = MAX_EP  # signal workers to finish cleanly
                    break
        else:
            break
    [w.join() for w in workers]
    torch.save(gnet.state_dict(), latest_ckpt)
    print(f"Final model saved to {latest_ckpt} (Best model at {best_ckpt}, Ep_r: {best_r:.1f})")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.plot(res)
    plt.ylabel('Moving average ep reward')
    plt.xlabel('Step')
    plt.title('A3C Training - EV Charging Station (With Deadline Penalty)')
    plt.savefig('../results/training_reward.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Graph saved to results/training_reward.png")
