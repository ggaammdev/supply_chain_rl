
import gymnasium as gym
import numpy as np
import envs  # Registers env
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import os

import os
import json

def load_config(config_path='config.json'):
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return None

def main():
    # Load Config for reporting
    full_config = load_config()
    if full_config:
        mode = full_config.get('active_mode', 'normal')
        config = full_config['modes'][mode]
        price_per_unit = config.get('price_per_unit', 100.0)
        print(f"Training with config mode: {mode} (Price: {price_per_unit})")
    else:
        price_per_unit = 100.0
        print("Config not found, using default price 100.0")

    # Create log dir
    log_dir = "logs/"
    os.makedirs(log_dir, exist_ok=True)
    models_dir = "models/"
    os.makedirs(models_dir, exist_ok=True)

    # 1. Create Environment
    # Use DummyVecEnv for VecNormalize support
    env = DummyVecEnv([lambda: Monitor(gym.make('SupplyChain-v0'), log_dir)])
    
    # 2. Add Normalization
    # Normalize observations and rewards. 
    # This is CRITICAL for convergence when rewards are > 10
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 3. Initialize Agent
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=0,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    # 4. Train
    print("Starting training...")
    TIMESTEPS = 1_000_000
    model.learn(total_timesteps=TIMESTEPS, progress_bar=True)
    print("Training complete!")

    # 5. Save Model AND Normalization Statistics
    model.save(f"{models_dir}/ppo_supply_chain")
    env.save(f"{models_dir}/vec_normalize.pkl")
    print(f"Model saved to {models_dir}")

    # 6. Evaluation Loop
    # We must disable training mode for normalization to use the moving average statistics
    env.training = False
    env.norm_reward = False # Don't normalize reward for evaluation visualization
    
    print("Running detailed evaluation...")
    obs = env.reset()
    
    # Tracking lists for distribution analysis
    rewards = []
    sales = []
    lost_sales = []
    holding_costs = []
    stockout_costs = []
    variable_costs = [] # Raw + Transport
    waste_costs = []
    
    # Run slightly longer to see steady state
    eval_steps = 200
    for _ in range(eval_steps):
        action, _states = model.predict(obs, deterministic=True)
        obs, r, dones, infos = env.step(action)
        
        # Access info from the first env in DummyVecEnv
        info = infos[0] 
        r = r[0]

        rewards.append(r)
        sales.append(info['sales'])
        lost_sales.append(info['lost_sales'])
        holding_costs.append(info['holding_cost'])
        stockout_costs.append(info['stockout_cost'])
        variable_costs.append(info['raw_material_cost'] + info['transport_cost'])
        waste_costs.append(info['waste'] * 10.0) # Waste Penalty is 10.0
        
        if dones[0]:
            obs = env.reset()
    
    # Convert to numpy for stats
    rewards = np.array(rewards)
    sales = np.array(sales)
    
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    theoretical_max_mean = np.mean(sales) * (100 - 5 - 2*2) # Price - Raw - Transport (approx per unit margin)
    # Note: Theoretical max is hard to pin because transport cost varies by leg, but 100-5-4=91 is decent estimate per unit sold.
    # A better theoretical max is "Perfect Sales (no lost sales) with zero holding cost". 
    # That would be demand * margin.
    # Let's use the actual sales margin as a baseline.

    print(f"\n--- Evaluation Report (N={eval_steps}) ---")
    print(f"Profit Distribution:")
    print(f"  Mean:   {mean_reward:8.2f}  (Std: {std_reward:6.2f})")
    print(f"  Min:    {np.min(rewards):8.2f}")
    print(f"  Max:    {np.max(rewards):8.2f}")
    print(f"  Median: {np.median(rewards):8.2f}")
    
    print(f"\nOperational Metrics (Mean per step):")
    print(f"  Sales:        {np.mean(sales):5.2f} / 20.0 (Target)")
    print(f"  Lost Sales:   {np.mean(lost_sales):5.2f}")
    
    print(f"\nCost Breakdown (Mean per step):")
    print(f"  Variable Cost:   {np.mean(variable_costs):6.2f} (COGS)")
    print(f"  Holding Cost:    {np.mean(holding_costs):6.2f} (Inventory)")
    print(f"  Stockout Cost:   {np.mean(stockout_costs):6.2f} (Penalty)")
    print(f"  Waste Cost:      {np.mean(waste_costs):6.2f} (Penalty)")
    
    print(f"\n--- Financial Summary ---")
    # Revenue = Sales * Price (Dynamic from Config)
    revenue = np.mean(sales) * price_per_unit 
    print(f"  Revenue:         {revenue:8.2f}")
    print(f"  - Var Costs:     {np.mean(variable_costs):8.2f}")
    print(f"  = Gross Margin:  {revenue - np.mean(variable_costs):8.2f}")
    print(f"  - Holding:       {np.mean(holding_costs):8.2f}")
    print(f"  - Stockout Pen:  {np.mean(stockout_costs):8.2f}")
    print(f"  - Waste Pen:     {np.mean(waste_costs):8.2f}")
    print(f"  = Net Profit:    {mean_reward:8.2f}")

if __name__ == "__main__":
    main()
