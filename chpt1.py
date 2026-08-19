import random
import matplotlib.pyplot as plt
from collections import Counter

# Define a list of weapons and their corresponding power
weapon_stats = {
    "Pistol": 10,
    "Rifle": 30,
    "Machine Gun": 40,
    "Sniper Rifle": 50,
    "Rocket Launcher": 70,
    "Bare Hands": 1
}

# Function to simulate one battle
def simulate_battle():
    weapon_a, weapon_b = random.choices(list(weapon_stats.items()), k=2)
    power_a, power_b = weapon_a[1], weapon_b[1]
    
    if power_a > power_b:
        winner = "Soldier A"
    elif power_a < power_b:
        winner = "Soldier B"
    else:
        winner = "Draw"
    
    return (weapon_a[0], weapon_b[0], winner)

# Run multiple simulations
num_simulations = 1000
battle_records = []
winner_list = []

for _ in range(num_simulations):
   print('add_your_answer')
   ############################################## 
   # add your answer
   ##############################################

# Plot the overall win/draw distribution
win_counter = Counter(winner_list)

plt.figure(figsize=(8, 5))
plt.bar(win_counter.keys(), win_counter.values(), color='skyblue')
plt.title("Battle Outcome Distribution (1000 simulations)")
plt.xlabel("Result")
plt.ylabel("Frequency")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Analyze how many times each weapon contributed to a win
weapon_win_counter = Counter()

for weapon_a, weapon_b, winner in battle_records:
    if winner == "Soldier A":
        weapon_win_counter[weapon_a] += 1
    elif winner == "Soldier B":
        weapon_win_counter[weapon_b] += 1

# Plot win count per weapon
plt.figure(figsize=(10, 5))
plt.bar(weapon_win_counter.keys(), weapon_win_counter.values(), color='orange')
plt.title("Number of Wins per Weapon")
plt.xlabel("Weapon")
plt.ylabel("Win Count")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
