from scripts.experiment_segment_allocation import select_allocations


def test_allocation_improves_weak_segment_without_crossing_budget():
    def row(cq, size, quality, frames=10):
        return {"cq": cq, "bytes": size, "vmaf": quality, "frames": frames}

    groups = [[row(20, 22, 95), row(26, 14, 89), row(32, 6, 88)],
              [row(20, 24, 92), row(26, 16, 78), row(32, 6, 67)]]
    uniform, tailored = select_allocations(groups, 30)
    assert [candidate["cq"] for candidate in uniform] == [26, 26]
    assert [candidate["cq"] for candidate in tailored] == [32, 20]
    assert select_allocations(groups, 11) == (None, None)
