from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import load_data
from clustering import fit_kmeans, evaluate_k, make_profile

def main():
    df = load_data()
    clustered, model, scaler, x, x_scaled = fit_kmeans(df, k=3)
    evaluation = evaluate_k(x_scaled)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    clustered.to_csv(out / "student_clusters.csv", index=False)
    make_profile(clustered).to_csv(out / "cluster_profile.csv", index=False)
    evaluation.to_csv(out / "evaluation.csv", index=False)
    print(f"Analyse terminée : {len(df)} étudiants, {clustered['Cluster'].nunique()} clusters.")
    print("\\nProfil des clusters :")
    print(make_profile(clustered).to_string(index=False))
    print("\\nÉvaluation de k :")
    print(evaluation.to_string(index=False))
    print(f"\\nFichiers enregistrés dans : {out}")

if __name__ == "__main__":
    main()
