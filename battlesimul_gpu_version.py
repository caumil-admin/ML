import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter

# 장치 설정 (GPU 사용 가능하면 GPU 사용)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weapon_status = {
    "권총": {"power": 10.0, "defense": 2.0, "random_factor": 0.25, "crit_chance": 0.10},
    "소총": {"power": 30.0, "defense": 5.0, "random_factor": 0.30, "crit_chance": 0.12},
    "기관총": {"power": 40.0, "defense": 8.0, "random_factor": 0.35, "crit_chance": 0.15},
    "저격소총": {"power": 50.0, "defense": 10.0, "random_factor": 0.40, "crit_chance": 0.20},
    "로켓런처": {"power": 70.0, "defense": 12.0, "random_factor": 0.50, "crit_chance": 0.25},
    "억까무기": {"power": 100.0, "defense": 100.0, "random_factor": 0.18, "crit_chance": 0.05},
    "핵폭탄": {"power": 999.0, "defense": 0.0, "random_factor": 0.60, "crit_chance": 0.00},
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


def battle_label(a_name: str, b_name: str):
    if a_name == "핵폭탄" or b_name == "핵폭탄":
        return 0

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


def build_dataset(num_samples: int = 50000):
    X, y = [], []
    for _ in range(num_samples):
        a_name, b_name = random.sample(weapon_names, 2)
        X.append(feature_vector(a_name, b_name))
        y.append(battle_label(a_name, b_name))

    X = torch.stack(X)
    y = torch.tensor(y, dtype=torch.long)
    return X, y


def save_loss_plot(train_losses, val_losses, filename="loss_curve.png"):
    plt.figure(figsize=(10, 5))
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    plt.plot(train_losses, label="Train Loss", marker="o")
    plt.plot(val_losses, label="Validation Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train / Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def train_with_early_stopping(model, train_loader, val_loader, epochs=100, patience=10):
    # 모델을 장치로 이동
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)

        avg_train_loss = train_loss / len(train_loader.dataset)
        avg_val_loss = val_loss / len(val_loader.dataset)
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"epoch={epoch + 1:03d} train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} best_val={best_val_loss:.4f}")

    save_loss_plot(train_losses, val_losses)
    # 학습 후 최적 모델 로드
    if torch.cuda.is_available():
        model.load_state_dict(torch.load('best_model.pth'))
    else:
        model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
    return model


def train_model():
    X, y = build_dataset(50000)
    train_size = int(len(X) * 0.8)
    train_X, val_X = X[:train_size], X[train_size:]
    train_y, val_y = y[:train_size], y[train_size:]

    train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=512, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_X, val_y), batch_size=512)

    model = BattleMLP()
    model = train_with_early_stopping(model, train_loader, val_loader, epochs=100, patience=10)
    return model


def compute_weapon_scores(model):
    # 모델을 한 번만 장치로 올리고 평가 모드로 전환
    model.to(device)
    model.eval()
    weapon_scores = {}
    with torch.no_grad():
        for weapon in weapon_names:
            opp_scores = []
            for opponent in weapon_names:
                if weapon == opponent:
                    continue
                x = feature_vector(weapon, opponent).to(device)
                probs = torch.softmax(model(x.unsqueeze(0)), dim=1)[0]
                win_prob = probs[1].item()  # A승리 확률
                opp_scores.append(win_prob)
            weapon_scores[weapon] = sum(opp_scores) / len(opp_scores)

    return dict(sorted(weapon_scores.items(), key=lambda item: item[1], reverse=True))


def save_score_plot(scores):
    plt.figure(figsize=(9, 5))
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    plt.bar(scores.keys(), scores.values(), color=["steelblue", "darkorange", "forestgreen", "tomato", "slateblue", "crimson", "goldenrod", "gray"])
    plt.title("무기별 딥러닝 예측 승률")
    plt.xlabel("무기")
    plt.ylabel("A승리 확률")
    plt.xticks(rotation=20)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("weapon_deep_learning_score.png")
    plt.close()


if __name__ == "__main__":
    print(f"Using device: {device}")
    print("딥러닝 학습 시작")
    model = train_model()
    scores = compute_weapon_scores(model)
    save_score_plot(scores)

    best_weapon, best_rate = max(scores.items(), key=lambda item: item[1])
    print("딥러닝으로 계산된 가장 강한 무기:", best_weapon)
    print("예상 승률:", best_rate)
    print("무기별 승률:")
    for weapon, rate in scores.items():
        print(f"  {weapon}: {rate:.4f}")


