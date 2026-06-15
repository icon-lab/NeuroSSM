import numpy as np
import pandas


def hcpTaskLoader(atlas, targetTask=None):
    researchGroups = ['emotion', 'gambling', 'language', 'motor', 'relational', 'social', 'memory']
    canonicalScanLengths = [176, 253, 316, 284, 232, 274, 405]

    # Q1 filter
    df = pandas.read_csv("./Dataset/Data/HCP_1200/Preprocessed/pheno.csv")
    Q1Subjects = set(df[df["Release"] == "Q1"]["Subject"].astype(str).tolist())
    print("Q1Subjects = {}".format(len(Q1Subjects)))

    # Load subjectDict
    if atlas == "AAL":
        subjectDict = np.load("./Dataset/Data/dataset_hcpTask_aal.npy", allow_pickle=True).item()
    elif atlas == "schaefer7_400":
        subjectDict = np.load("./Dataset/Data/dataset_hcpTask_schaefer.npy", allow_pickle=True).item()
    else:
        raise ValueError(f"Unknown atlas: {atlas}")

    # Helpers
    def normalize_task(name):
        return "memory" if name.lower() == "wm" else name

    def task_label(tname):
        return researchGroups.index(normalize_task(tname))

    def canonical_len(tname):
        return canonicalScanLengths[task_label(tname)]

    def to_RxT(x, needed_len):
        x = np.asarray(x)
        if x.ndim != 2:
            return x

        # Already ROI x T
        if x.shape[1] == needed_len:
            return x

        # T x ROI -> transpose
        if x.shape[0] == needed_len:
            return x.T

        # Atlas-specific fallback (Schaefer)
        if atlas == "schaefer7_400":
            if x.shape[0] == 400:
                return x
            if x.shape[1] == 400:
                return x.T

        return x

    # Build valid subject sets per task
    valid_subjects_by_task = {}

    for raw_task in subjectDict.keys():
        t = normalize_task(raw_task)
        if t not in researchGroups:
            continue

        needed_len = canonical_len(t)
        sset = set()

        for sid, x in subjectDict[raw_task].items():
            if sid not in Q1Subjects:
                continue

            x_rxT = to_RxT(x, needed_len)
            if x_rxT.ndim == 2 and x_rxT.shape[1] == needed_len:
                sset.add(sid)

        valid_subjects_by_task[t] = sset

    missing = [t for t in researchGroups if t not in valid_subjects_by_task]
    if missing:
        raise RuntimeError(
            f"Subject dict missing tasks needed for completeness: {missing}. "
            f"Available tasks: {list(subjectDict.keys())}"
        )

    eligible_subjects = set.intersection(*[valid_subjects_by_task[t] for t in researchGroups])

    # Build final scan list
    subjectDatas, subjectIds, labels = [], [], []

    for raw_task in subjectDict.keys():
        t = normalize_task(raw_task)
        if t not in researchGroups:
            continue

        label = task_label(t)
        needed_len = canonical_len(t)

        for sid, x in subjectDict[raw_task].items():
            if sid not in eligible_subjects:
                continue

            x_rxT = to_RxT(x, needed_len)
            if x_rxT.ndim != 2 or x_rxT.shape[1] != needed_len:
                continue

            subjectDatas.append(x_rxT)  # ROI x T
            subjectIds.append(sid)
            labels.append(label)

    # Stats
    n_scans = len(subjectDatas)
    n_subjects = len(set(subjectIds))

    classWeights = []
    if len(labels) > 0:
        counts = [float(np.sum(np.array(labels) == i)) for i in range(int(np.max(labels)) + 1)]
        classWeights = 1 / np.array(counts)
        classWeights = classWeights / np.sum(classWeights)

    print(
        f"HCP TASK data : # scans = {n_scans}, "
        f"# subjects = {n_subjects}, "
        f"check 7 * #subjects = {7 * n_subjects}, "
        f"chance levels = {[f'{w:.4f}' for w in classWeights] if len(classWeights) else 'N/A'}"
    )

    if targetTask is not None:
        return subjectDatas, labels, subjectIds

    return subjectDatas, subjectIds
