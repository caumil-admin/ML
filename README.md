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
```python
weapon_status = {
    "권총": {"power": 10.0, "defense": 2.0, "random_factor": 0.25, "crit_chance": 0.10},
    "소총": {"power": 30.0, "defense": 5.0, "random_factor": 0.30, "crit_chance": 0.12},
    "기관총": {"power": 40.0, "defense": 8.0, "random_factor": 0.35, "crit_chance": 0.15},
    "저격소총": {"power": 50.0, "defense": 10.0, "random_factor": 0.40, "crit_chance": 0.20},
    "로켓런처": {"power": 70.0, "defense": 12.0, "random_factor": 0.50, "crit_chance": 0.25},
    "맨손": {"power": 1.0, "defense": 0.0, "random_factor": 0.10, "crit_chance": 0.02},
}

weapon_names = list(weapon_status.keys())
weapon_index = {name: idx for idx, name in enumerate(weapon_names)}
FEATURE_DIM = 8

def feature_vector(a_name: str, b_name: str):
    a = weapon_status[a_name]
    b = weapon_status[b_name]
    return torch.tensor(
        [
            a["power"], a["defense"], a["random_factor"], a["crit_chance"],
            b["power"], b["defense"], b["random_factor"], b["crit_chance"],
        ],
        dtype=torch.float32,
    )
```

```python
def battle_label(a_name: str, b_name: str):

    a = weapon_status[a_name]
    b = weapon_status[b_name]

    a_damage = a["power"] * (1 + a["random_factor"] * (random.random() * 2 - 1))
    b_damage = b["power"] * (1 + b["random_factor"] * (random.random() * 2 - 1))

    if random.random() < a["crit_chance"]:
        a_damage *= 1.5
    if random.random() < b["crit_chance"]:
        b_damage *= 1.5

    a_net = max(a_damage - b["defense"] * 0.8, 1.0)
    b_net = max(b_damage - a["defense"] * 0.8, 1.0)

    if a_net > b_net:
        return 1
    if a_net < b_net:
        return 2
    return 0
```

```python
# 추가된 것!! 머신러닝 모델 MLP 선택
class BattleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)
```

## DL(battle_suimulation_learning.ipynb)
```python
weapon_status = {
    "권총": {"power": 10.0, "defense": 2.0},
    "소총": {"power": 30.0, "defense": 5.0},
    "기관총": {"power": 40.0, "defense": 10.0},
    "저격소총": {"power": 50.0, "defense": 50.0},
    "로켓런처": {"power": 70.0, "defense": 8.0},
    "맨손": {"power": 1.0, "defense": 0.0},
}

weapon_names = list(weapon_status.keys())
weapon_index = {name: idx for idx, name in enumerate(weapon_names)}
FEATURE_DIM = 4

def feature_vector(a_name: str, b_name: str) -> torch.Tensor:
    """두 무기를 받아 모델의 입력으로 사용할 4차원 벡터를 만든다.

    구성:
        [A_power, A_defense, B_power, B_defense]

    이렇게 만든 벡터는 신경망의 입력으로 들어가며,
    모델은 이 값만 보고 어떤 무기가 더 유리한지 학습한다.
    """
    a = weapon_status[a_name]
    b = weapon_status[b_name]

    return torch.tensor(
        [
            a["power"], a["defense"],
            b["power"], b["defense"],
        ],
        dtype=torch.float32,
    )

# 올바른 사용 예시
sample_vector = feature_vector("권총", "소총")
print("feature_vector 결과:", sample_vector)
print("값의 의미:", sample_vector.tolist())

# 실제로는 이 벡터가 데이터셋 X에 저장된다.
# [A 공격력, A 방어력, B 공격력, B 방어력]
assert sample_vector.tolist() == [10.0, 2.0, 30.0, 5.0]
```

```python
def battle_label(a_name: str, b_name: str) -> int:
    """두 무기 간 전투 결과를 계산하여 라벨을 반환한다.

    반환값:
        1 -> 무기 A 승리
        2 -> 무기 B 승리
        0 -> 무승부

    전투 규칙:
        순손상 = max(공격력 - 상대방 방어력 * 0.8, 1.0)
    """
    a = weapon_status[a_name]
    b = weapon_status[b_name]

    a_net = max(a["power"] - b["defense"] * 0.8, 1.0)
    b_net = max(b["power"] - a["defense"] * 0.8, 1.0)

    if a_net > b_net:
        return 1
    if a_net < b_net:
        return 2
    return 0

# 올바른 사용 예시
print("권총 vs 소총:", battle_label("권총", "소총"))
print("소총 vs 권총:", battle_label("소총", "권총"))

# 실제로는 데이터셋의 타깃 y로 사용됨
# 1 = A 승, 2 = B 승, 0 = 무승부
```

```python
class BattleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)

model = BattleMLP()
print(model)
```

### 번외
> competition_strategy_20260817
