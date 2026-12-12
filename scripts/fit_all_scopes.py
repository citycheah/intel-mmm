"""Batch fits 12/12 (4 OEMs x 3 EU markets) MMM artifacts into `gold/mmm_artifacts/`."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from intel_core.storage import read_parquet_table

from intel_mmm.pipeline import run_mmm_pipeline

logger = logging.getLogger(__name__)


def fit_all_scopes(
    *,
    lakehouse_dir: str | Path,
    brands: list[str] | None = None,
    countries: list[str] | None = None,
    draws: int = 400,
    tune: int = 400,
    chains: int = 2,
    seed: int = 42,
    run_bayesian: bool = True,
    mirror_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    root = Path(lakehouse_dir).resolve()
    gold_dir = root / "gold"
    panel_path = gold_dir / "gold_mmm_weekly_panel"
    proxy_panel_path = gold_dir / "gold_mmm_proxy_weekly_panel"
    theme_path = gold_dir / "gold_theme_spend_weekly"
    artifacts_root = gold_dir / "mmm_artifacts"

    panel_df = read_parquet_table(panel_path, table_name="gold_mmm_weekly_panel")
    proxy_df = (
        read_parquet_table(proxy_panel_path, table_name="gold_mmm_weekly_panel")
        if proxy_panel_path.exists()
        else None
    )
    theme_src = theme_path if theme_path.exists() else None

    target_brands = brands or ["BMW", "Mercedes-Benz", "Audi", "Porsche"]
    target_countries = countries or ["DE", "FR", "GB"]

    available = {
        (str(b), str(c))
        for b, c in panel_df[["brand_id", "country_iso"]].drop_duplicates().itertuples(index=False, name=None)
    }

    summary: list[dict[str, Any]] = []
    for brand in target_brands:
        for country in target_countries:
            if (brand, country) not in available:
                logger.warning("Skipping %s_%s (absent in gold_mmm_weekly_panel)", brand, country)
                continue
            out_dir = artifacts_root / f"{brand}_{country}"
            res = run_mmm_pipeline(
                panel_df,
                brand_id=brand,
                country_iso=country,
                theme_source=theme_src,
                output_dir=out_dir,
                run_bayesian=run_bayesian,
                draws=draws,
                tune=tune,
                chains=chains,
                random_seed=seed,
            )
            diag = res["diagnostics"]
            ladder = {r["tier"]: r for r in diag.get("ladder_comparison", [])}
            t3 = ladder.get("tier3_bayesian_pymc_nutpie", {})
            t2 = ladder.get("tier2_ridge_adstock_hill", {})

            if diag["outcome_metric_name"] != "google_trends_index" and proxy_df is not None and not proxy_df.empty:
                sub_proxy = proxy_df[(proxy_df["brand_id"] == brand) & (proxy_df["country_iso"] == country)]
                if not sub_proxy.empty:
                    run_mmm_pipeline(
                        sub_proxy,
                        brand_id=brand,
                        country_iso=country,
                        theme_source=theme_src,
                        output_dir=out_dir,
                        run_bayesian=run_bayesian,
                        draws=draws,
                        tune=tune,
                        chains=chains,
                        random_seed=seed,
                        proxy_only_filenames=True,
                    )

            summary.append(
                {
                    "scope": f"{brand}_{country}",
                    "outcome_metric_name": diag["outcome_metric_name"],
                    "champion_tier": diag["champion_tier"],
                    "convergence_passed": diag["convergence_passed"],
                    "max_rhat": t3.get("max_rhat"),
                    "r2": t3.get("r2") if diag["champion_tier"] == "tier3_bayesian_pymc_nutpie" else t2.get("r2"),
                    "roas_claim_blocked": diag["roas_claim_blocked"],
                }
            )

    if mirror_dir is not None:
        mirror_artifacts = Path(mirror_dir).resolve() / "gold" / "mmm_artifacts"
        mirror_artifacts.mkdir(parents=True, exist_ok=True)
        for item in artifacts_root.iterdir():
            if item.is_dir():
                dest = mirror_artifacts / item.name
                shutil.copytree(item, dest, dirs_exist_ok=True)

    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fit all 12 OEM x market MMM scopes")
    parser.add_argument("--lakehouse-dir", required=True)
    parser.add_argument("--brands", default="BMW,Mercedes-Benz,Audi,Porsche")
    parser.add_argument("--countries", default="DE,FR,GB")
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--tune", type=int, default=400)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bayesian", action="store_true")
    parser.add_argument("--mirror-dir", default=None)
    args = parser.parse_args()

    brands_list = [b.strip() for b in args.brands.split(",") if b.strip()]
    countries_list = [c.strip().upper() for c in args.countries.split(",") if c.strip()]
    summary = fit_all_scopes(
        lakehouse_dir=args.lakehouse_dir,
        brands=brands_list,
        countries=countries_list,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        seed=args.seed,
        run_bayesian=not args.no_bayesian,
        mirror_dir=args.mirror_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
