
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class SupplyChainEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, config_path='config.json'):
        super(SupplyChainEnv, self).__init__()
        
        # Load Configuration
        import json
        import os
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                full_config = json.load(f)
            self.mode = full_config.get('active_mode', 'normal')
            self.config = full_config['modes'][self.mode]
            print(f"SupplyChainEnv: Loaded configuration for mode '{self.mode}'")
        else:
            # Fallback defaults if config missing
            print("SupplyChainEnv: Config file not found, using defaults.")
            self.config = {
                "price_per_unit": 100.0,
                "raw_material_cost": 5.0,
                "transport_cost": 2.0,
                "holding_cost": 0.1,
                "stockout_penalty": 20.0,
                "waste_penalty": 10.0,
                "demand_dist": "poisson",
                "demand_mean": 20,
                "supplier_delay_prob": 0.0
            }

        # --- Constants & Configuration ---
        self.NUM_RAW_MATERIALS = 5
        self.MAX_INVENTORY = 1000
        self.MAX_ORDER = 40 
        
        # Costs and Prices (From Config)
        self.PRICE_PER_UNIT = self.config['price_per_unit']
        self.RAW_MATERIAL_COST = self.config['raw_material_cost']
        self.TRANSPORT_COST = self.config['transport_cost']
        self.HOLDING_COST = self.config['holding_cost']
        self.STOCKOUT_PENALTY = self.config['stockout_penalty']
        self.WASTE_PENALTY = self.config['waste_penalty']
        
        # Dynamics Parameters
        self.demand_dist = self.config.get('demand_dist', 'poisson')
        self.demand_mean = self.config.get('demand_mean', 20)
        self.demand_min = self.config.get('demand_min', 5)
        self.demand_max = self.config.get('demand_max', 35)
        self.supplier_delay_prob = self.config.get('supplier_delay_prob', 0.0)

        # Lead Times (ranges or means)
        # We will implement lead times using queues (buffers)
        self.lead_time_raw_range = (3, 7)
        self.lead_time_prod_range = (1, 2)
        self.lead_time_dist_mean = 2
        self.lead_time_shop_mean = 1

        # --- Action Space ---
        # 0-4: Order quantity for Raw Material i (0 to MAX_ORDER)
        # 5: Ship quantity Factory -> Distributor
        # 6: Ship quantity Distributor -> Shop
        # flattened: [RM1, RM2, RM3, RM4, RM5, F_to_D, D_to_S]
        # Normalized to [-1, 1] for better RL stability
        self.action_space = spaces.Box(
            low=-1, 
            high=1, 
            shape=(7,), 
            dtype=np.float32
        )

        # --- Observation Space ---
        # 0-4: Raw Material Inventory Levels
        # 5: Factory Finished Goods Inventory
        # 6: Distributor Inventory
        # 7: Shop Inventory
        # 8: Recent Demand (for context)
        # 9: Total Incoming Raw Materials (all types summed)
        # 10: Total In Production
        # 11: Total In Transit (Factory -> Distributor)
        # 12: Total In Transit (Distributor -> Shop)
        self.observation_space = spaces.Box(
            low=0, 
            high=self.MAX_INVENTORY * 10, # Allow some buffer overflow in obs
            shape=(13,), 
            dtype=np.float32
        )

        # --- State Variables ---
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Inventories
        self.raw_material_stock = np.zeros(self.NUM_RAW_MATERIALS, dtype=np.float32)
        self.factory_stock = 0.0
        self.distributor_stock = 0.0
        self.shop_stock = 0.0
        
        # Pipelines (Queues for lead times)
        # Each item in queue: {'amount': X, 'ticks_remaining': T}
        self.incoming_raw_materials = [] 
        self.production_line = []
        self.shipping_factory_to_dist = []
        self.shipping_dist_to_shop = []

        self.current_demand = 0.0
        self.total_profit = 0.0
        
        return self._get_obs(), {}

    def _get_obs(self):
        # Calculate pipeline totals
        total_incoming_raw = sum(np.sum(s['amount']) for s in self.incoming_raw_materials)
        total_in_production = sum(s['amount'] for s in self.production_line)
        total_transit_f_d = sum(s['amount'] for s in self.shipping_factory_to_dist)
        total_transit_d_s = sum(s['amount'] for s in self.shipping_dist_to_shop)
        
        obs = np.concatenate([
            self.raw_material_stock,
            [self.factory_stock],
            [self.distributor_stock],
            [self.shop_stock],
            [self.current_demand],
            [total_incoming_raw],
            [total_in_production],
            [total_transit_f_d],
            [total_transit_d_s]
        ])
        return obs.astype(np.float32)

    def step(self, action):
        # 0. Rescale Action from [-1, 1] to [0, MAX_ORDER]
        # (action + 1) / 2 * MAX_ORDER
        scaled_action = (np.array(action) + 1.0) / 2.0 * self.MAX_ORDER
        scaled_action = np.clip(scaled_action, 0, self.MAX_ORDER)
        
        # Unpack actions
        order_raw = scaled_action[0:5] # Size 5
        ship_factory_to_dist = scaled_action[5]
        ship_dist_to_shop = scaled_action[6]

        # 1. Demand Generation (Dynamic based on Config)
        if self.demand_dist == 'uniform':
             # Uniform distribution [min, max]
             self.current_demand = self.np_random.integers(self.demand_min, self.demand_max)
        else:
             # Default Poisson
             self.current_demand = self.np_random.poisson(self.demand_mean)

        # --- PROCESS PIPELINES (Move time forward) ---
        
        # Track Waste (Overflow)
        waste = 0.0

        # A. Raw Material Arrivals
        arrived_raw = np.zeros(self.NUM_RAW_MATERIALS)
        new_incoming_raw = []
        # Supplier Reliability: Dynamic Probability
        for shipment in self.incoming_raw_materials:
            # Random delay simulates supplier issues
            if self.supplier_delay_prob > 0 and self.np_random.random() < self.supplier_delay_prob:
                shipment['ticks_remaining'] += self.np_random.integers(1, 4) # Delay 1-3 days
            
            shipment['ticks_remaining'] -= 1
            if shipment['ticks_remaining'] <= 0:
                # Add to arrival accumulator
                arrived_raw = np.add(arrived_raw, shipment['amount'])
            else:
                new_incoming_raw.append(shipment)
        self.incoming_raw_materials = new_incoming_raw
        
        # Update RM Stock and clamp
        self.raw_material_stock += arrived_raw
        for i in range(self.NUM_RAW_MATERIALS):
            if self.raw_material_stock[i] > self.MAX_INVENTORY:
                waste += (self.raw_material_stock[i] - self.MAX_INVENTORY)
                self.raw_material_stock[i] = self.MAX_INVENTORY
        
        # B. Production Line
        produced_goods = 0.0
        new_production_line = []
        for batch in self.production_line:
            batch['ticks_remaining'] -= 1
            if batch['ticks_remaining'] <= 0:
                produced_goods += batch['amount']
            else:
                new_production_line.append(batch)
        self.production_line = new_production_line
        
        self.factory_stock += produced_goods
        if self.factory_stock > self.MAX_INVENTORY:
            waste += (self.factory_stock - self.MAX_INVENTORY)
            self.factory_stock = self.MAX_INVENTORY

        # C. Factory -> Distributor
        arrived_at_dist = 0.0
        new_shipping_f_d = []
        for shipment in self.shipping_factory_to_dist:
            shipment['ticks_remaining'] -= 1
            if shipment['ticks_remaining'] <= 0:
                arrived_at_dist += shipment['amount']
            else:
                new_shipping_f_d.append(shipment)
        self.shipping_factory_to_dist = new_shipping_f_d
        
        self.distributor_stock += arrived_at_dist
        if self.distributor_stock > self.MAX_INVENTORY:
            waste += (self.distributor_stock - self.MAX_INVENTORY)
            self.distributor_stock = self.MAX_INVENTORY

        # D. Distributor -> Shop
        arrived_at_shop = 0.0
        new_shipping_d_s = []
        for shipment in self.shipping_dist_to_shop:
            shipment['ticks_remaining'] -= 1
            if shipment['ticks_remaining'] <= 0:
                arrived_at_shop += shipment['amount']
            else:
                new_shipping_d_s.append(shipment)
        self.shipping_dist_to_shop = new_shipping_d_s
        
        self.shop_stock += arrived_at_shop
        if self.shop_stock > self.MAX_INVENTORY:
            waste += (self.shop_stock - self.MAX_INVENTORY)
            self.shop_stock = self.MAX_INVENTORY

        # --- EXECUTE ACTIONS (New Orders/Shipments) ---

        # 1. Place Raw Material Orders
        # They don't cost immediately usually, but let's account for cost when ordered or arrived. 
        # Accounting when ORDERED is simpler for RL reward assignment (immediate penalty).
        raw_material_cost = np.sum(order_raw) * self.RAW_MATERIAL_COST
        
        # Schedule arrivals
        for i in range(self.NUM_RAW_MATERIALS):
            if order_raw[i] > 0:
                lead_time = self.np_random.integers(self.lead_time_raw_range[0], self.lead_time_raw_range[1] + 1)
                # We store individual shipments per material type? 
                # Simplification: incoming_raw_materials list will store vectors of size 5
                self.incoming_raw_materials.append({
                    'amount': np.zeros(self.NUM_RAW_MATERIALS), 
                    'ticks_remaining': lead_time
                })
                # Set the specific index
                self.incoming_raw_materials[-1]['amount'][i] = order_raw[i]

        # 2. Production (Factory)
        # We can only produce if we have ALL 5 raw materials.
        # It's a "Kitting" process. One unit of Product requires 1 unit of EACH Raw Material.
        # Determine max possible production based on current stock
        max_production_possible = np.min(self.raw_material_stock)
        
        # Does the agent decide how much to produce? 
        # The prompt says: "Raw materials are kitted once all five are available."
        # "Production is constrained by the bottleneck"
        # Implication: Production is automatic or maximized based on available materials?
        # Standard Supply Chain games (Beer Game etc) often have production as a decision or auto.
        # Task description: "Production & Manufacturing ... Steps" -> "Simulate steps"
        # Let's assume FACTORY decided to PRODUCE everything it can?
        # OR: The agent manages inventory explicitly.
        # Given the Action Space defined in Plan: "Factory Shipment" logic is explicit. 
        # However, "Production" action is missing in the Plan's Action Space.
        # Plan says: "Factory Production: Converts Raw Materials to Finished Goods... Constrained by bottleneck"
        # Dynamics Step 2: "Order Processing... Factory Production... Converts..."
        # It implies AUTOMATIC production of whatever is available in RM inventory.
        
        production_amount = max_production_possible
        # Consume RM
        self.raw_material_stock -= production_amount
        
        # Add to production pipeline
        if production_amount > 0:
            lead_time = self.np_random.integers(self.lead_time_prod_range[0], self.lead_time_prod_range[1] + 1)
            self.production_line.append({
                'amount': production_amount,
                'ticks_remaining': lead_time
            })
            
        # 3. Ship Factory -> Distributor
        # Can only ship what we have
        actual_ship_f_d = min(self.factory_stock, ship_factory_to_dist)
        self.factory_stock -= actual_ship_f_d
        
        if actual_ship_f_d > 0:
            lead_time = int(self.np_random.normal(self.lead_time_dist_mean, 0.5))
            lead_time = max(1, lead_time) # Minimum 1 day
            self.shipping_factory_to_dist.append({
                'amount': actual_ship_f_d,
                'ticks_remaining': lead_time
            })
            
        transport_cost_f_d = actual_ship_f_d * self.TRANSPORT_COST

        # 4. Ship Distributor -> Shop
        actual_ship_d_s = min(self.distributor_stock, ship_dist_to_shop)
        self.distributor_stock -= actual_ship_d_s
        
        if actual_ship_d_s > 0:
            lead_time = int(self.np_random.normal(self.lead_time_shop_mean, 0.2))
            lead_time = max(1, lead_time)
            self.shipping_dist_to_shop.append({
                'amount': actual_ship_d_s,
                'ticks_remaining': lead_time
            })

        transport_cost_d_s = actual_ship_d_s * self.TRANSPORT_COST

        # --- FULFILL DEMAND (Shop) ---
        sales = min(self.shop_stock, self.current_demand)
        lost_sales = self.current_demand - sales
        
        self.shop_stock -= sales
        
        # --- CALCULATE REWARD ---
        revenue = sales * self.PRICE_PER_UNIT
        holding_costs = (np.sum(self.raw_material_stock) + self.factory_stock + self.distributor_stock + self.shop_stock) * self.HOLDING_COST
        stockout_penalty = lost_sales * self.STOCKOUT_PENALTY
        
        reward = revenue - raw_material_cost - transport_cost_f_d - transport_cost_d_s - holding_costs - stockout_penalty - (waste * self.WASTE_PENALTY)
        
        self.total_profit += reward
        
        # Terminate?
        # Continuous task usually, but we can set a horizon in the wrapper or Trainer.
        # Let's return False for terminated, False for truncated
        terminated = False
        truncated = False
        
        info = {
            "demand": self.current_demand,
            "sales": sales,
            "lost_sales": lost_sales,
            "production": production_amount,
            "revenue": revenue,
            "profit": reward,
            "waste": waste,
            "holding_cost": holding_costs,
            "transport_cost": transport_cost_f_d + transport_cost_d_s,
            "raw_material_cost": raw_material_cost,
            "stockout_cost": stockout_penalty,
        }
        
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        print(f"Stocks | RM: {self.raw_material_stock} | Fact: {self.factory_stock:.1f} | Dist: {self.distributor_stock:.1f} | Shop: {self.shop_stock:.1f}")
        print(f"Demand: {self.current_demand} | Sales: {self.current_demand - (self.current_demand - min(self.shop_stock, self.current_demand))}")
