from env import WSNEnv
from baseline import run_round_robin, evaluate_round_robin


# -------------------------------
# SINGLE RUN (DEMO PURPOSE)
# -------------------------------
def test_single_run():
    env = WSNEnv()

    result = run_round_robin(env)

    print("\n" + "="*40)
    print(" ROUND ROBIN - SINGLE RUN ")
    print("="*40)

    print(f"Network Lifetime : {result['steps']}")
    print(f"Packets Delivered: {result['packets_delivered']}")
    print(f"Energy Used      : {result['total_energy_used']:.2f}")
    print(f"Energy/Packet    : {result['energy_per_packet']:.4f}")


# -------------------------------
# MULTI RUN (ACTUAL EVALUATION)
# -------------------------------
def test_multi_run(runs=10):
    summary = evaluate_round_robin(WSNEnv, runs=runs)

    print("\n" + "="*40)
    print(" ROUND ROBIN - MULTI RUN ")
    print("="*40)

    print(f"Lifetime      : {summary['lifetime_mean']:.2f} ± {summary['lifetime_std']:.2f}")
    print(f"Packets       : {summary['packets_mean']:.2f} ± {summary['packets_std']:.2f}")
    print(f"Energy Used   : {summary['energy_mean']:.2f} ± {summary['energy_std']:.2f}")


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    test_single_run()
    test_multi_run()