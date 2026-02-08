# Supply Chain RL Simulator

This project builds a **Reinforcement Learning (RL) Supply Chain Optimizer** that trains an autonomous agent to master complex logistics decisions. The core objective is to maximize **Long-Term Profitability** by dynamically adjusting inventory levels in response to stochastic demand and supply constraints. The agent learns to balance the trade-off between holding excess stock (incurring high storage costs) and running lean (risking stockouts and lost revenue), effectively discovering the optimal "service level" for any given economic scenario.

The simulation models a realistic multi-echelon supply chain: **Raw Materials** take 3-7 days to arrive (with random supplier delays), are converted into **Finished Goods** at a Factory (1-2 days), shipped to a **Distributor** (2 days), and finally reach the **Shop** (1 day) to meet customer demand. Demand is stochastic, fluctuating between 5 and 35 units per day. The agent observes current inventory levels and incoming shipments at every stage and must decide how much to order and ship. Crucially, it faces **Lead Time Constraints**—decisions made today only impact stock levels weeks later, requiring the agent to forecast and plan ahead using deep reinforcement learning principles.

We tested the agent in various economic scenarios. In a **High Margin** setting, it learned to hold safety stock to capture sales. However, in a **Low Margin** "Just-In-Time" scenario (Price $50, Holding Cost $2/day), the agent discovered a profound truth: holding inventory for ~12 days cost more than the profit margin of the product. It correctly identified that the business model was broken and slashed sales to minimize losses. This demonstrates the agent's ability not just to optimize logistics, but to make high-level strategic decisions based on the underlying unit economics.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/your-username/supply-chain-rl.git
    cd supply-chain-rl
    ```

2.  **Create and Activate Virtual Environment**:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install "stable-baselines3[extra]" gymnasium pandas matplotlib
    ```

## Usage

### 1. Configure the Scenario
All simulation parameters are controlled by `config.json`. Open this file and set `"active_mode"` to one of the following:

*   `"normal"`: Balanced scenario. Profitable.
*   `"hard"`: Highly volatile demand and unreliable suppliers.
*   `"low_margin"`: High holding costs and low margins. Extremely difficult.
*   `"profitable"`: Tuned scenario with higher price and moderate costs.

Example `config.json`:
```json
{
    "active_mode": "profitable",
    "modes": { ... }
}
```

### Configuration Parameters

| Parameter | Description |
| :--- | :--- |
| **`price_per_unit`** | Revenue gained per unit sold. High price encourages holding stock; low price forces "Just-in-Time". |
| **`raw_material_cost`** | Cost paid to supplier per unit. |
| **`transport_cost`** | Cost moved between stages (Factory->Dist->Shop). |
| **`holding_cost`** | **Critical**: Cost per unit *per day* for storage. High values make inventory toxic to profit. |
| **`stockout_penalty`** | Artificial penalty for missing a sale. High values force safety stock; 0 allows strategic stockouts. |
| **`waste_penalty`** | Penalty for warehouse overflow (>1000 units). |
| **`demand_dist`** | `"poisson"` (Stable) or `"uniform"` (Volatile). |
| **`demand_mean`** | Average daily demand (for Poisson). |
| **`supplier_delay_prob`** | Probability (0.0-1.0) of raw material arrival delay (1-3 days). Forces safety stock buffers. |

### 2. Train and Evaluate
Run the training script. This will train a PPO agent for 1,000,000 timesteps and then run a detailed financial evaluation.

```bash
python3 train.py
```

### 3. Analyze Results
The script will output a detailed financial report, including:
*   **Net Profit Distribution** (Mean, Min, Max)
*   **Operational Metrics** (Sales per step, Lost Sales)
*   **Cost Breakdown** (Variable COGS, Holding Costs, Stockout Penalties)

## Project Structure

*   `envs/supply_chain_env.py`: The Gymnasium environment enforcing the supply chain logic.
*   `train.py`: The training script using Stable Baselines 3 (PPO).
*   `config.json`: Configuration file for simulation parameters.
*   `supply_chain_flow.md`: Detailed description of the supply chain mechanics.
*   `walkthrough.md`: Detailed analysis of the agent's performance across different scenarios.
