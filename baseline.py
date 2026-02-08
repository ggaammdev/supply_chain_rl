import gymnasium as gym
import numpy as np
from envs.supply_chain_env import SupplyChainEnv
import pandas as pd
import json

class BaseStockAgent:
    def __init__(self, env, safety_factor=1.5):
        """
        A simple Base Stock Policy agent.
        Target Inventory = Mean Demand * (Lead Time + Safety Factor)
        Action = max(0, Target - (Current Stock + In Transit))
        """
        self.env = env
        self.safety_factor = safety_factor
        
        # Determine Lead Times (approximate, since they are stochastic)
        # Raw: ~5 days
        # Prod: ~1.5 days
        # Dist: ~2 days
        # Shop: ~1 day
        self.lt_raw = 5.0
        self.lt_prod = 1.5
        self.lt_dist = 2.0
        self.lt_shop = 1.0
        
        # Mean Demand
        self.mean_demand = env.config.get('demand_mean', 20.0)
        if env.config.get('demand_dist') == 'uniform':
             # If uniform [min, max], mean is (min+max)/2
             d_min = env.config.get('demand_min', 5)
             d_max = env.config.get('demand_max', 35)
             self.mean_demand = (d_min + d_max) / 2.0
        
        # Calculate Targets
        # Base Stock = Mean Demand * (Lead Time for THIS stage + Safety Buffer)
        # Note: In a multi-echelon chain, downstream demand propagates up. 
        # Ideally, we calculate targets based on cumulative lead time or echelon stock.
        # Simplification: Local Base Stock policy.
        
        self.target_raw = self.mean_demand * (self.lt_raw * safety_factor)
        self.target_factory = self.mean_demand * (self.lt_prod * safety_factor)
        self.target_dist = self.mean_demand * (self.lt_dist * safety_factor)
        self.target_shop = self.mean_demand * (self.lt_shop * safety_factor)
        
        print(f"Baseline Agent Initialized.")
        print(f"Mean Demand: {self.mean_demand}")
        print(f"Targets | Raw: {self.target_raw:.1f} | Factory: {self.target_factory:.1f} | Dist: {self.target_dist:.1f} | Shop: {self.target_shop:.1f}")

    def predict(self, obs, deterministic=True):
        # Observation indices based on SupplyChainEnv:
        # 0-4: Raw Material Stock
        # 5: Factory Stock
        # 6: Dist Stock
        # 7: Shop Stock
        # 9: Incoming Raw
        # 10: In Production
        # 11: In Transit F->D
        # 12: In Transit D->S
        
        # Extract State
        raw_stocks = obs[0:5]
        factory_stock = obs[5]
        dist_stock = obs[6]
        shop_stock = obs[7]
        
        incoming_raw = obs[9]
        total_production = obs[10]
        transit_f_d = obs[11]
        transit_d_s = obs[12]
        
        actions = []
        
        # 1. Raw Material Ordering 
        # We need enough raw material for future production.
        # Current Position = Stock + Incoming
        # Since incoming_raw is TOTAL, and raw_stocks is vector, we simplify:
        # Assume we want each RM type to be at target/5? Or Target is per material?
        # Let's assume Target Raw is TOTAL.
        
        # Heuristic: Split target equally? Or demand requires 1 of each?
        # Yes, 1 product = 1 of each RM. So each RM needs `mean_demand` capacity.
        # Target per material = Mean Demand * Lead Time * Safety
        target_per_material = self.target_raw # Actually target_raw was calculated using mean_demand. 
        # Wait, if demand is 20 products, we need 20 of EACH raw material.
        # So target_raw should be maintained for EACH material.
        
        # Since we don't have per-material incoming visibility in obs (only total),
        # we have a limitation in the new observation space for this specific baseline rule 
        # if we strictly follow the obs vector.
        # However, for the baseline, let's assume we order to top up each material.
        # But we only see TOTAL incoming. This is a weakness of the customized Obs space for RL.
        # Workaround: Assume incoming is evenly distributed or just order conservatively.
        # Better: Implementation trick - The wrapper hides individual incoming, but inside env it exists.
        # For this external agent using only `obs`, we have to estimate.
        # Estimation: incoming_per_material = incoming_raw / 5
        
        est_incoming_per_mat = incoming_raw / 5.0
        
        for i in range(5):
            current_pos = raw_stocks[i] + est_incoming_per_mat
            order_qty = max(0, target_per_material - current_pos)
            actions.append(order_qty)
            
        # 2. Factory -> Distributor Shipment
        # Target Stock at Distributor
        # We want to push inv to Distributor to meet its target? 
        # Or Factory sends everything it produces?
        # Standard logic: Downstream pulls. Distributor orders from Factory.
        # Policy: Ship to bring Distributor + In-Transit up to Target?
        # Current Position Dist = Dist Stock + In Transit (F->D)
        
        pos_dist = dist_stock + transit_f_d
        ship_f_d = max(0, self.target_dist - pos_dist)
        # Cap by available factory stock
        ship_f_d = min(ship_f_d, factory_stock)
        actions.append(ship_f_d)

        # 3. Distributor -> Shop Shipment
        # Shop pulls from Distributor
        pos_shop = shop_stock + transit_d_s
        ship_d_s = max(0, self.target_shop - pos_shop)
        ship_d_s = min(ship_d_s, dist_stock)
        actions.append(ship_d_s)
        
        # Normalize actions to [-1, 1] for key compatibility if needed?
        # The env expects actions in [-1, 1].
        # We need to inverse the normalization: 
        # scaled = (action + 1) / 2 * MAX_ORDER
        # action = (scaled / MAX_ORDER * 2) - 1
        
        MAX_ORDER = 40.0
        
        # Clip to MAX_ORDER
        final_actions = []
        for a in actions:
            clipped = min(a, MAX_ORDER)
            # Normalize
            norm = (clipped / MAX_ORDER * 2.0) - 1.0
            final_actions.append(norm)
            
        return np.array(final_actions), None

def run_baseline():
    env = SupplyChainEnv()
    agent = BaseStockAgent(env, safety_factor=2.0)
    
    obs, _ = env.reset()
    
    rewards = []
    sales = []
    lost_sales = []
    holding_costs = []
    stockout_costs = []
    waste_costs = []
    
    steps = 200
    print(f"\nRunning Baseline for {steps} steps...")
    
    for _ in range(steps):
        action, _ = agent.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        
        rewards.append(reward)
        sales.append(info['sales'])
        lost_sales.append(info['lost_sales'])
        holding_costs.append(info['holding_cost'])
        stockout_costs.append(info['stockout_cost'])
        waste_costs.append(info['waste'] * env.WASTE_PENALTY)
        
        if terminated:
            obs, _ = env.reset()

    # Stats
    print(f"\n--- Baseline Results (Mode: {env.mode}) ---")
    print(f"Mean Reward: {np.mean(rewards):.2f}")
    print(f"Mean Sales:  {np.mean(sales):.2f}")
    print(f"Holding Cost:{np.mean(holding_costs):.2f}")
    print(f"Stockout Cost:{np.mean(stockout_costs):.2f}")
    print(f"Waste Cost:   {np.mean(waste_costs):.2f}")

if __name__ == "__main__":
    run_baseline()
