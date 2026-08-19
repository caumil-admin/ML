# ML
cau_machine_learning_class_by_prof_yoo_and_ta_ahn


## rule-base(chpt1.py)
```python
# Define a list of weapons and their corresponding power
weapon_stats = {
    "Pistol": 10,
    "Rifle": 30,
    "Machine Gun": 40,
    "Sniper Rifle": 50,
    "Rocket Launcher": 70,
    "Bare Hands": 1
}
```

```python
# Function to simulate one battle
def simulate_battle():
    weapon_a, weapon_b = random.choices(list(weapon_stats.items()), k=2)
    power_a, power_b = weapon_a[1], weapon_b[1]
    if power_a > power_b: winner = "Soldier A"
    elif power_a < power_b: winner = "Soldier B"
    else: winner = "Draw"
    return (weapon_a[0], weapon_b[0], winner)
```

## ML(battlesimul_gpu_version.py)

## DL(battle_suimulation_learning.ipynb)

### 번외
> competition_strategy_20260817
> 
