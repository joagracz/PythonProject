import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Simulation parameters
# ==========================================
T: float = 100.0
dt: float = 0.1
n_simulations: int = 100
random_seed: int = 42

N: int = 1000

beta: float = 0.3  # Współczynnik transmisji zakażenia
gamma: float = 0.1  # Tempo zdrowienia
sigma: float = 0.2  # Nieużywane w SIR (zostawione dla spójności interfejsu z SEIR)
tau: float = 1.0  # Intensywność kontaktu (domyślnie 1.0 przed podpięciem sieci)

# Początkowe liczebności populacji
n_S: int = 990
n_I: int = 10
n_R: int = 0
n_E: int = 0  # W modelu SIR zawsze 0


# ==========================================
# 2. Funkcja pojedynczej / wielokrotnej symulacji SIR
# ==========================================
def run_sir_simulation(
        T: float = 100.0,
        dt: float = 0.1,
        n_simulations: int = 100,
        random_seed: int = 42,
        N: int = 1000,
        beta: float = 0.3,
        gamma: float = 0.1,
        tau: float = 1.0,
        n_S: int = 990,
        n_I: int = 10,
        n_R: int = 0,
        contact_network=None  # Miejsce na przyszły graf (np. networkx.Graph) od zespołu od sieci
) -> list[dict]:
    # Walidacja spójności populacji na starcie
    assert n_S + n_I + n_R == N, "Suma n_S + n_I + n_R musi być równa N!"

    rng = np.random.default_rng(random_seed)
    n_steps: int = int(round(T / dt))

    # Stałe prawdopodobieństwo wyzdrowienia pojedynczego agenta w kroku dt
    p_recover: float = 1.0 - np.exp(-gamma * dt)

    # Kody stanów epidemiologicznych dla poszczególnych osobników
    # 0 = S (podatny), 1 = I (zakażony), 2 = R (wyzdrowiały)
    STATE_S = 0
    STATE_I = 1
    STATE_R = 2

    # Simulation results (lista wszystkich słowników dla n symulacji)
    results: list[dict] = []

    # ---------------------------------------------------------
    # PĘTLA 1: Liczba symulacji (Monte Carlo)
    # ---------------------------------------------------------
    for sim in range(n_simulations):
        time: float = 0.0

        # Inicjalizacja wektora stanów dla N osobników w populacji
        states = np.array(
            [STATE_S] * n_S + [STATE_I] * n_I + [STATE_R] * n_R,
            dtype=np.int8
        )
        # Losowe wymieszanie kolejności osobników w populacji
        rng.shuffle(states)

        # Słownik przejścia jednej symulacji (stan początkowy t = 0.0)
        trajectory: dict[str, list] = {
            "Time": [round(time, 4)],
            "S": [int(np.sum(states == STATE_S))],
            "E": [0],  # W SIR brak stanu E, ale trzymamy klucz dla zgodności z SEIR
            "I": [int(np.sum(states == STATE_I))],
            "R": [int(np.sum(states == STATE_R))],
        }

        # ---------------------------------------------------------
        # PĘTLA 2: Liczba kroków czasowych
        # ---------------------------------------------------------
        for step in range(n_steps):
            current_I = trajectory["I"][-1]

            # Kopia stanów na potrzeby synchronicznej aktualizacji po pętli po osobnikach
            next_states = states.copy()

            # Prawdopodobieństwo zakażenia przy jednorodnym mieszaniu (gdy brak jeszcze sieci)
            if contact_network is None:
                # Siła infekcji: beta * tau * (odsetek zakażonych w populacji)
                infection_rate = beta * tau * (current_I / N)
                p_infect_uniform = 1.0 - np.exp(-infection_rate * dt)

            # Losujemy z góry liczby z przedziału [0, 1) dla wszystkich N osobników w tym kroku
            random_draws = rng.random(N)

            # ---------------------------------------------------------
            # PĘTLA 3: Liczba osobników w populacji
            # ---------------------------------------------------------
            for i in range(N):
                current_state = states[i]

                # Warunki zmiany stanu epidemiologicznego
                if current_state == STATE_S:
                    if contact_network is None:
                        p_infect = p_infect_uniform
                    else:
                        # GOTOWY HAK POD SIEĆ KONTAKTÓW:
                        # Liczymy, ilu sąsiadów osobnika `i` w grafie ma obecnie stan STATE_I
                        neighbors = list(contact_network.neighbors(i))
                        infected_neighbors = sum(1 for nb in neighbors if states[nb] == STATE_I)
                        p_infect = 1.0 - np.exp(-beta * tau * infected_neighbors * dt)

                    if random_draws[i] < p_infect:
                        next_states[i] = STATE_I

                elif current_state == STATE_I:
                    if random_draws[i] < p_recover:
                        next_states[i] = STATE_R

                # Osobniki w stanie STATE_R pozostają w stanie STATE_R (brak przejścia)

            # Aktualizacja stanów populacji (po sprawdzeniu wszystkich osobników)
            states = next_states
            time += dt

            # Zliczanie osobników w poszczególnych grupach
            count_S = int(np.sum(states == STATE_S))
            count_I = int(np.sum(states == STATE_I))
            count_R = int(np.sum(states == STATE_R))

            # Zapis kroku do trajectory
            trajectory["Time"].append(round(time, 4))
            trajectory["S"].append(count_S)
            trajectory["E"].append(0)
            trajectory["I"].append(count_I)
            trajectory["R"].append(count_R)

        # Zapis wyników pojedynczej symulacji do listy results
        results.append(trajectory)

    return results


import numpy as np
import matplotlib.pyplot as plt


def plot_sir_results(results: list[dict], show_all_trajectories: bool = True) -> None:
    """
    Rysuje wykresy dynamiki epidemii SIR dla wyników symulacji Monte Carlo.

    Parametry:
    - results: lista słowników trajectory z funkcji run_sir_simulation
    - show_all_trajectories: czy rysować w tle wszystkie pojedyncze symulacje
    """
    time = np.array(results[0]["Time"])

    # Zamiana listy słowników na macierze o wymiarach (n_simulations, n_time_steps)
    S_all = np.array([traj["S"] for traj in results])
    I_all = np.array([traj["I"] for traj in results])
    R_all = np.array([traj["R"] for traj in results])

    # Obliczenie średniej oraz odchylenia standardowego w każdym kroku czasowym
    S_mean, S_std = S_all.mean(axis=0), S_all.std(axis=0)
    I_mean, I_std = I_all.mean(axis=0), I_all.std(axis=0)
    R_mean, R_std = R_all.mean(axis=0), R_all.std(axis=0)

    # Paleta kolorów spójna dla stanów epidemiologicznych
    colors = {
        "S": "#1f77b4",  # niebieski (Podatni)
        "I": "#d62728",  # czerwony (Zakażeni)
        "R": "#2ca02c",  # zielony (Wyzdrowiali)
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # =========================================================================
    # WYKRES 1: Pełny przebieg S, I, R (średnia + odchylenie standardowe)
    # =========================================================================
    ax1 = axes[0]

    for label, mean, std, color, name in [
        ("S", S_mean, S_std, colors["S"], "Podatni (S)"),
        ("I", I_mean, I_std, colors["I"], "Zakażeni (I)"),
        ("R", R_mean, R_std, colors["R"], "Wyzdrowiali (R)"),
    ]:
        ax1.plot(time, mean, label=name, color=color, linewidth=2)
        ax1.fill_between(
            time,
            np.maximum(0, mean - std),
            mean + std,
            color=color,
            alpha=0.2,
        )

    ax1.set_title(f"Dynamika modelu SIR (średnia ± SD, n={len(results)})")
    ax1.set_xlabel("Czas (t)")
    ax1.set_ylabel("Liczba osobników")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="right")

    # =========================================================================
    # WYKRES 2: Krzywa zakażeń I(t) — porównanie pojedynczych realizacji
    # =========================================================================
    ax2 = axes[1]

    if show_all_trajectories:
        for i in range(len(results)):
            ax2.plot(
                time,
                I_all[i],
                color=colors["I"],
                alpha=0.12,
                linewidth=0.8,
                label="Pojedyncze symulacje" if i == 0 else "",
            )

    ax2.plot(
        time,
        I_mean,
        color="black",
        linewidth=2.2,
        label="Średnia liczba zakażonych I(t)",
    )

    ax2.set_title("Rozrzut stochastyczny krzywej zakażeń I(t)")
    ax2.set_xlabel("Czas (t)")
    ax2.set_ylabel("Liczba zakażonych osobników")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.show()
# ==========================================
# 3. Uruchomienie i szybka weryfikacja
# ==========================================
if __name__ == "__main__":
    results = run_sir_simulation(
        T=T,
        dt=dt,
        n_simulations=n_simulations,
        random_seed=random_seed,
        N=N,
        beta=beta,
        gamma=gamma,
        tau=tau,
        n_S=n_S,
        n_I=n_I,
        n_R=n_R
    )

    print(f"Wykonano symulacji: {len(results)}")
    print(f"Liczba punktów czasowych w 1. symulacji: {len(results[0]['Time'])}")
    print("Stan końcowy (t = 100.0) dla 1. symulacji:")
    print(
        f"S={results[0]['S'][-1]}, "
        f"I={results[0]['I'][-1]}, "
        f"R={results[0]['R'][-1]}"
    )
    plot_sir_results(results)