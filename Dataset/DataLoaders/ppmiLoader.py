import pickle
import numpy as np


def ppmiLoader(atlas=None, targetTask=None):
    # Resolve file path
    if atlas is None:
        file_path = "./Dataset/Data/dataset_ppmi_atlas-AAL-3V2.pickle"
    else:
        a = str(atlas).lower()
        if a in ("aal", "aal3", "aal-3v2", "aal_3v2", "aal3v2"):
            file_path = "./Dataset/Data/dataset_ppmi_atlas-AAL-3V2.pickle"
        else:
            raise ValueError(f"Unknown/unsupported atlas for PPMI: {atlas}")

    # Load pickle
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    dataset = data[0]
    label_part = data[1]

    # Label mapping
    parkinson_classes = {"PD"}
    non_parkinson_classes = {"Control"}

    # Collect samples
    x, y, subject_ids = [], [], []

    for class_name, subjects_in_class in dataset.items():
        if class_name not in label_part:
            print(f"[WARNING] Class '{class_name}' not found in label_part. Skipping.")
            continue

        if class_name in parkinson_classes:
            label_val = 1
        elif class_name in non_parkinson_classes:
            label_val = 0
        else:
            print(f"[WARNING] Unrecognized class '{class_name}'. Skipping.")
            continue

        # subjectId -> augmentCount
        label_subjects = {
            subj["subjectId"]: subj.get("augmentCount", [])
            for subj in label_part[class_name]
        }

        for subj in subjects_in_class:
            subj_id_str = subj.get("subjectId", None)
            if subj_id_str is None:
                continue

            if subj_id_str not in label_subjects:
                print(f"[WARNING] Subject {subj_id_str} missing from label_part. Skipping.")
                continue

            all_graphs = subj.get("graphs", [])
            if len(all_graphs) == 0:
                continue

            chosen_graph = np.array(all_graphs[0]).squeeze()

            if chosen_graph.ndim != 2 or chosen_graph.shape[1] != 209:
                try:
                    chosen_graph = chosen_graph.reshape((-1, 209))
                except Exception as e:
                    print(
                        f"[WARNING] Could not reshape subject {subj_id_str}, "
                        f"graph index 0 to (*, 209). Error: {e}"
                    )
                    continue

            try:
                subj_id = int(subj_id_str)
            except:
                subj_id = subj_id_str

            x.append(chosen_graph)
            y.append(label_val)
            subject_ids.append(subj_id)

    # Stats
    n_scans = len(x)
    uniq_subjects = np.unique(subject_ids) if len(subject_ids) > 0 else []
    n_subjects = len(uniq_subjects)
    chance = (np.sum(y) / len(y)) if len(y) > 0 else 0.0

    disease_subjects = np.unique([sid for sid, lab in zip(subject_ids, y) if lab == 1]) if len(y) else []
    healthy_subjects = np.unique([sid for sid, lab in zip(subject_ids, y) if lab == 0]) if len(y) else []

    if targetTask is not None:
        print(
            f"PPMI data : # scans = {n_scans}, "
            f"# subjects = {n_subjects}, "
            f"chance level = {chance:.4f}"
        )
        print(
            f"Parkinson's subjects: {len(disease_subjects)} ({y.count(1)} scans) | "
            f"Healthy subjects: {len(healthy_subjects)} ({y.count(0)} scans)"
        )
        return x, y, subject_ids

    print(f"PPMI data : # scans = {n_scans}, # subjects = {n_subjects}")
    return x, subject_ids
