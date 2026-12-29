import os
import pandas as pd
import numpy as np
import glob
import argparse


# OOD datasets to include — LFWPeople and Food101 dropped from the default discovery order.
OOD_DATASETS = ["SVHN", "CIFAR100", "GTSRB", "Places365"]


def df_to_markdown(df):
    """Convert pandas DataFrame to Markdown string with fallback if tabulate is unavailable."""
    try:
        return df.to_markdown(index=False)
    except Exception:
        headers = list(df.columns)
        header_row = "| " + " | ".join(headers) + " |"
        sep_row = "| " + " | ".join(["---"] * len(headers)) + " |"
        body_rows = []
        for _, row in df.iterrows():
            str_vals = [str(row[h]) for h in headers]
            body_rows.append("| " + " | ".join(str_vals) + " |")
        return "\n".join([header_row, sep_row] + body_rows)


def analyze_directory(base_dirs=None, output_file=None, verbose=True):
    """
    Scan evaluation CSV files, extract classification/misclassification/OOD metrics,
    and print/save Markdown tables.

    The reported metrics include alpha0, max modified probability, max_alpha,
    vacuity, differential entropy, mutual information, and head disagreement.
    """
    if base_dirs is None:
        base_dirs = ["saved_models_medl", "saved_models"]
    elif isinstance(base_dirs, str):
        base_dirs = [base_dirs]

    # Collect all CSV files across specified base directories.
    csv_files = []
    for bdir in base_dirs:
        if os.path.exists(bdir):
            if os.path.isfile(bdir) and bdir.endswith('.csv'):
                csv_files.append(bdir)
            else:
                found = glob.glob(os.path.join(bdir, "**/*.csv"), recursive=True)
                csv_files.extend(found)

    if not csv_files:
        if verbose:
            print(f"[Analyze] No CSV files found in: {base_dirs}")
        return None

    if verbose:
        print(f"[Analyze] Found {len(csv_files)} CSV evaluation file(s) across {base_dirs}.")

    # First pass: discover all OOD datasets present in CSV files.
    discovered_ood = set()
    valid_csvs = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            if df.empty or 'seed' not in df.columns:
                continue
            valid_csvs.append(csv_path)
            if 'ood_dataset_name' in df.columns:
                discovered_ood.update(df['ood_dataset_name'].dropna().unique())
        except Exception:
            continue

    if not valid_csvs:
        if verbose:
            print("[Analyze] No valid evaluation CSV files containing 'seed' column found.")
        return None

    canonical_ood_order = [
        "SVHN", "CIFAR100", "CIFAR10", "GTSRB", "KMNIST", "FMNIST", "Food101",
    ]

    def ood_sort_key(d):
        return (canonical_ood_order.index(d) if d in canonical_ood_order else 999, d)

    if discovered_ood:
        ood_datasets = sorted(list(discovered_ood), key=ood_sort_key)
    else:
        ood_datasets = list(OOD_DATASETS)

    summary_data = []
    noise_summary_data = []
    cifar10c_summary_data = []

    # Keep the output order stable.
    new_metric_specs = {
        'alpha0': 'Alpha0',
        'max_modified_prob': 'Max Projected Prob',
        'max_alpha': 'Max Alpha',
        'mi': 'Mutual Information',
        'diff_ent': 'Differential Entropy',
        'standard_um': 'Standard UM',
        'vacuity': 'Vacuity',
        'disagreement': 'Head Disagreement',
    }

    for csv_path in valid_csvs:
        try:
            df = pd.read_csv(csv_path)
            available_metric_keys = list(new_metric_specs)
            folder_name = os.path.basename(os.path.dirname(csv_path))
            file_name = os.path.basename(csv_path).replace('.csv', '')

            # Extract human-readable experiment label.
            if '_feat_' in folder_name:
                label = folder_name.split('_feat_')[-1]
            elif '_feat_' in file_name:
                label = file_name.split('_feat_')[-1]
            elif folder_name not in ['saved_models', 'saved_models_medl', 'baseline', 'frozen_approach']:
                label = f"{folder_name}/{file_name}" if folder_name != file_name else folder_name
            else:
                label = file_name

            if {'noise_std', 'accuracy'}.issubset(df.columns):
                noise_metric_keys = list(new_metric_specs)
                grouped_noise = df.groupby('noise_std', sort=True)
                noise_rows = []
                for noise_std, noise_df in grouped_noise:
                    row = {
                        'Noise Std': f'{float(noise_std):.3f}',
                        'Accuracy (%)': (
                            f"{noise_df['accuracy'].mean():.2f} "
                            f"±{noise_df['accuracy'].std(ddof=1) if len(noise_df) > 1 else 0.0:.2f}"
                        ),
                    }
                    for metric_key in noise_metric_keys:
                        for suffix, display_suffix in (
                            ('apr', 'AUPR (%)'),
                            ('auroc', 'AUROC (%)'),
                        ):
                            column = f'noise_{metric_key}_{suffix}'
                            if column not in noise_df.columns:
                                row[f"{new_metric_specs[metric_key]} {display_suffix}"] = '—'
                                continue
                            value_mean = noise_df[column].mean()
                            value_std = noise_df[column].std(ddof=1) if len(noise_df) > 1 else 0.0
                            row[f"{new_metric_specs[metric_key]} {display_suffix}"] = (
                                f"{value_mean:.2f} ±{value_std:.2f}"
                            )
                    noise_rows.append(row)
                noise_summary_data.append((label, pd.DataFrame(noise_rows)))
                continue

            if {'corruption', 'severity'}.issubset(df.columns):
                cifar10c_metric_keys = list(new_metric_specs)
                metric_columns = {
                    metric_key: {
                        suffix: f'ood_{metric_key}_{suffix}'
                        for suffix in ('apr', 'auroc')
                    }
                    for metric_key in cifar10c_metric_keys
                }

                cifar10c_rows = []
                for severity in range(1, 6):
                    severity_df = df[df['severity'] == severity]
                    row = {
                        'C': severity,
                        'Corruption Types': severity_df['corruption'].nunique(),
                    }
                    for metric_key, columns in metric_columns.items():
                        for suffix, column in columns.items():
                            display_suffix = 'AUPR (%)' if suffix == 'apr' else 'AUROC (%)'
                            if column not in severity_df.columns:
                                row[f"{new_metric_specs[metric_key]} {display_suffix}"] = '—'
                                continue
                            if severity_df.empty:
                                row[f"{new_metric_specs[metric_key]} {display_suffix}"] = '—'
                                continue
                            means_by_seed = (
                                severity_df.groupby(['seed', 'corruption'])[column]
                                .mean()
                                .groupby('seed')
                                .mean()
                            )
                            metric_mean = means_by_seed.mean()
                            metric_std = means_by_seed.std(ddof=1) if len(means_by_seed) > 1 else 0.0
                            row[f"{new_metric_specs[metric_key]} {display_suffix}"] = (
                                f"{metric_mean:.2f} ±{metric_std:.2f}"
                            )
                    cifar10c_rows.append(row)
                cifar10c_summary_data.append((label, pd.DataFrame(cifar10c_rows)))
                continue

            # ID metrics (deduplicated per seed).
            id_df = df.drop_duplicates(subset=['seed'])

            # Classification Accuracy.
            acc_raw = id_df['id_accuracy'].mean()
            acc_std_raw = id_df['id_accuracy'].std() if len(id_df) > 1 else 0.0
            id_acc_mean = acc_raw * 100 if acc_raw <= 1.0 else acc_raw
            id_acc_std = acc_std_raw * 100 if acc_raw <= 1.0 else acc_std_raw

            base_row = {
                'Experiment': label,
                'Cls Acc (%)': f"{id_acc_mean:.2f} ±{id_acc_std:.2f}",
            }

            # Misclassification Detection — Max Projected Probability AUPR.
            if 'id_max_modified_prob_apr' in id_df.columns:
                mp_mis_raw = id_df['id_max_modified_prob_apr'].mean()
                mp_mis_std_raw = id_df['id_max_modified_prob_apr'].std() if len(id_df) > 1 else 0.0
                mp_mis_mean = mp_mis_raw * 100 if mp_mis_raw <= 1.0 else mp_mis_raw
                mp_mis_std = mp_mis_std_raw * 100 if mp_mis_raw <= 1.0 else mp_mis_std_raw
                base_mis_mp = f"{mp_mis_mean:.2f} ±{mp_mis_std:.2f}"
            else:
                base_mis_mp = '—'

            # Uncertainty Mass / Alpha0 Mis-detect AUPR.
            if 'id_alpha0_apr' in id_df.columns:
                um_mis_raw = id_df['id_alpha0_apr'].mean()
                um_mis_std_raw = id_df['id_alpha0_apr'].std() if len(id_df) > 1 else 0.0
                um_mis_mean = um_mis_raw * 100 if um_mis_raw <= 1.0 else um_mis_raw
                um_mis_std = um_mis_std_raw * 100 if um_mis_raw <= 1.0 else um_mis_std_raw
                base_mis_um = f"{um_mis_mean:.2f} ±{um_mis_std:.2f}"
            else:
                base_mis_um = '—'

            row_mp = base_row.copy()
            row_mp['Mis Detect (%)'] = base_mis_mp

            row_um = base_row.copy()
            row_um['Mis Detect (%)'] = base_mis_um

            # New v1 / router metrics.
            new_metric_rows = {}
            new_metric_means = {}
            for metric_key in available_metric_keys:
                column = f'id_{metric_key}_apr'
                if column in id_df.columns:
                    raw_value = id_df[column].mean()
                    raw_std = id_df[column].std() if len(id_df) > 1 else 0.0
                    scale = 100 if raw_value <= 1.0 else 1
                    mis_detect = f"{raw_value * scale:.2f} ±{raw_std * scale:.2f}"
                else:
                    mis_detect = '—'
                new_metric_rows[metric_key] = {
                    **base_row,
                    'Mis Detect (%)': mis_detect,
                }

            mp_means = []
            alpha0_means = []

            if 'ood_dataset_name' in df.columns:
                for ood in ood_datasets:
                    ood_df = df[df['ood_dataset_name'] == ood]
                    if ood_df.empty:
                        row_mp[f'→{ood}'] = '—'
                        row_um[f'→{ood}'] = '—'
                        for metric_key in available_metric_keys:
                            new_metric_rows[metric_key][f'→{ood}'] = '—'
                        continue

                    if 'ood_max_modified_prob_apr' in ood_df.columns:
                        mp = ood_df['ood_max_modified_prob_apr'].mean()
                        mps = ood_df['ood_max_modified_prob_apr'].std() if len(ood_df) > 1 else 0.0
                        mp_val = mp * 100 if mp <= 1.0 else mp
                        mps_val = mps * 100 if mp <= 1.0 else mps
                        row_mp[f'→{ood}'] = f"{mp_val:.2f} ±{mps_val:.2f}"
                        mp_means.append(mp_val)
                    else:
                        row_mp[f'→{ood}'] = '—'

                    if 'ood_alpha0_apr' in ood_df.columns:
                        um = ood_df['ood_alpha0_apr'].mean()
                        ums = ood_df['ood_alpha0_apr'].std() if len(ood_df) > 1 else 0.0
                        um_val = um * 100 if um <= 1.0 else um
                        ums_val = ums * 100 if um <= 1.0 else ums
                        row_um[f'→{ood}'] = f"{um_val:.2f} ±{ums_val:.2f}"
                        alpha0_means.append(um_val)
                    else:
                        row_um[f'→{ood}'] = '—'

                    for metric_key in available_metric_keys:
                        column = f'ood_{metric_key}_apr'
                        if column not in ood_df.columns:
                            new_metric_rows[metric_key][f'→{ood}'] = '—'
                            continue
                        value = ood_df[column].mean()
                        std = ood_df[column].std() if len(ood_df) > 1 else 0.0
                        value_display = value * 100 if value <= 1.0 else value
                        std_display = std * 100 if value <= 1.0 else std
                        new_metric_rows[metric_key][f'→{ood}'] = (
                            f"{value_display:.2f} ±{std_display:.2f}"
                        )
                        new_metric_means.setdefault(metric_key, []).append(value_display)

            if mp_means:
                row_mp['Mean OOD'] = f"{np.mean(mp_means):.2f}"
            else:
                row_mp['Mean OOD'] = '—'

            if alpha0_means:
                row_um['Mean OOD'] = f"{np.mean(alpha0_means):.2f}"
            else:
                row_um['Mean OOD'] = '—'

            for metric_key in available_metric_keys:
                values = new_metric_means.get(metric_key, [])
                new_metric_rows[metric_key]['Mean OOD'] = f"{np.mean(values):.2f}" if values else '—'

            summary_data.append((row_mp, row_um, new_metric_rows))

        except Exception as e:
            if verbose:
                print(f"[Analyze] Error reading {csv_path}: {e}")

    if not summary_data and not noise_summary_data and not cifar10c_summary_data:
        if verbose:
            print("[Analyze] No valid metric data extracted.")
        return None

    df_mp = pd.DataFrame([x[0] for x in summary_data]).sort_values('Experiment') if summary_data else None
    df_um = pd.DataFrame([x[1] for x in summary_data]).sort_values('Experiment') if summary_data else None
    metric_tables = {
        metric_key: pd.DataFrame([
            item[2][metric_key]
            for item in summary_data
            if metric_key in item[2]
        ]).sort_values('Experiment')
        for metric_key in new_metric_specs
        if metric_key not in {'alpha0', 'max_modified_prob'}
        if any(metric_key in x[2] for x in summary_data)
    }

    if output_file is None:
        output_file = 'results_table.md'

    with open(output_file, 'w') as f:
        if summary_data:
            f.write("# Evidential Deep Learning Experiment Results\n\n")
            f.write(f"> Evaluated on OOD Datasets: {', '.join(ood_datasets)}\n\n")

            f.write("## Alpha0 (Uncertainty Mass) AUPR\n\n")
            f.write(df_to_markdown(df_um) + "\n\n")

            f.write("---\n\n")
            f.write("## Max Projected Prob (Max Modified Probability) AUPR\n\n")
            f.write(df_to_markdown(df_mp) + "\n")

            for metric_key, metric_df in metric_tables.items():
                f.write("\n---\n\n")
                f.write(f"## {new_metric_specs[metric_key]} AUPR\n\n")
                f.write(df_to_markdown(metric_df) + "\n")
        elif noise_summary_data or cifar10c_summary_data:
            f.write("# CIFAR-10 Robustness Evaluation Results\n")

        for index, (label, noise_df) in enumerate(noise_summary_data):
            if summary_data or index or cifar10c_summary_data:
                f.write("\n---\n\n")
            else:
                f.write("\n\n")
            f.write(f"## CIFAR-10 Noise Results — {label}\n\n")
            f.write(df_to_markdown(noise_df) + "\n")

        for index, (label, cifar10c_df) in enumerate(cifar10c_summary_data):
            if summary_data or noise_summary_data or index:
                f.write("\n---\n\n")
            else:
                f.write("\n\n")
            f.write(f"## CIFAR-10-C Results — {label}\n\n")
            f.write(
                "C ∈ {1, 2, 3, 4, 5} denotes corruption severity; metrics are "
                "averaged across corruption types for each severity.\n\n"
            )
            f.write(df_to_markdown(cifar10c_df) + "\n")

    if verbose:
        print(f"\nResults saved to: {output_file}\n")
        if summary_data:
            print("=== Alpha0 (Uncertainty Mass) ===")
            print(df_um.to_string(index=False))
            print("\n=== Max Projected Prob ===")
            print(df_mp.to_string(index=False))
            for metric_key, metric_df in metric_tables.items():
                print(f"\n=== {new_metric_specs[metric_key]} ===")
                print(metric_df.to_string(index=False))
        for label, noise_df in noise_summary_data:
            print(f"\n=== CIFAR-10 Noise Results — {label} ===")
            print(noise_df.to_string(index=False))
        for label, cifar10c_df in cifar10c_summary_data:
            print(f"\n=== CIFAR-10-C Results — {label} ===")
            print(cifar10c_df.to_string(index=False))

    return df_mp, df_um, metric_tables


def main():
    parser = argparse.ArgumentParser(
        description="Analyze EDL experiment results and output Markdown tables with Cls Acc, Mis Detect, and OOD metrics."
    )
    parser.add_argument(
        '--dir', '-d', nargs='+', default=None,
        help="Directories or CSV files to analyze (default: saved_models_medl and saved_models)."
    )
    parser.add_argument(
        '--out', '-o', type=str, default='results_table.md',
        help="Output markdown file path (default: results_table.md)."
    )
    args = parser.parse_args()

    analyze_directory(base_dirs=args.dir, output_file=args.out, verbose=True)


if __name__ == '__main__':
    main()
