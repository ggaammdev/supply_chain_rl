from gymnasium.envs.registration import register
from envs.supply_chain_env import SupplyChainEnv

register(
    id='SupplyChain-v0',
    entry_point='envs.supply_chain_env:SupplyChainEnv',
)
