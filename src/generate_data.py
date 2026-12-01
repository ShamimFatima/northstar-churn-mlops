import argparse
import numpy as np
import pandas as pd

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["DSL", "Fiber optic", "None"]
PAYMENTS = ["Electronic check", "Credit card", "Bank transfer", "Mailed check"]

def generate(n, seed, drift=False):
    rng = np.random.default_rng(seed)
    contract = rng.choice(
        CONTRACTS, n,
        p=[0.70, 0.18, 0.12] if drift else [0.55, 0.25, 0.20]
    )
    tenure = np.clip(np.round(rng.gamma(2, 14, n)), 1, 72).astype(int)
    internet = rng.choice(INTERNET, n, p=[0.35, 0.45, 0.20])
    base = np.select(
        [internet == "Fiber optic", internet == "DSL"],
        [85.0, 55.0], default=25.0
    )
    monthly = np.round(np.clip(
        base + rng.normal(0, 12, n) + (15 if drift else 0),
        18, 140
    ), 2)
    total = np.round(tenure * monthly * rng.uniform(0.90, 1.05, n), 2)
    payment = rng.choice(PAYMENTS, n, p=[0.35, 0.22, 0.22, 0.21])
    support_calls = rng.poisson(2.5 if drift else 1.5, n)
    senior = rng.binomial(1, 0.16, n)
    products = rng.integers(1, 6, n)
    last_login = np.clip(np.round(rng.exponential(10, n)), 0, 120).astype(int)

    z = (
        -2.0
        + 1.3 * (contract == "Month-to-month")
        - 0.8 * (contract == "Two year")
        - 0.035 * tenure
        + 0.015 * (monthly - 60)
        + 0.35 * support_calls
        + 0.5 * (internet == "Fiber optic")
        + 0.8 * ((internet == "Fiber optic") & (monthly > 90))
        + 0.4 * (payment == "Electronic check")
        + 0.3 * senior
        + 0.02 * last_login
        - 0.2 * (products - 1)
        + rng.normal(0, 0.5, n)
    )

    probability = 1 / (1 + np.exp(-z))
    churn = rng.binomial(1, probability)

    retention_call = np.where(
        churn == 1,
        rng.binomial(1, 0.90, n),
        rng.binomial(1, 0.03, n)
    )

    df = pd.DataFrame({
        "customer_id": [f"NS{seed:03d}-{i:06d}" for i in range(n)],
        "tenure_months": tenure,
        "contract": contract,
        "internet_service": internet,
        "monthly_charges": monthly,
        "total_charges": total,
        "payment_method": payment,
        "support_calls": support_calls,
        "senior_citizen": senior,
        "num_products": products,
        "last_login_days": last_login,
        "retention_call_made": retention_call,
        "churn": churn
    })

    df.loc[rng.random(n) < 0.02, "total_charges"] = np.nan
    df.loc[rng.random(n) < 0.03, "payment_method"] = np.nan
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--no-label", action="store_true")
    parser.add_argument("--duplicates", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = generate(args.n, args.seed, args.drift)

    if args.duplicates:
        duplicates = df.sample(args.duplicates, random_state=args.seed)
        df = pd.concat([df, duplicates], ignore_index=True)
        df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    if args.no_label:
        df = df.drop(columns=["churn", "retention_call_made"])

    df.to_csv(args.out, index=False)
    print(f"Created {len(df)} rows x {df.shape[1]} columns: {args.out}")

if __name__ == "__main__":
    main()
