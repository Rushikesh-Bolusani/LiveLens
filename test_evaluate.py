import numpy as np
import pytest
import evaluate as E


def rows():
    rng = np.random.default_rng(0)
    out = []
    for i in range(40):
        lab = "ai" if i % 2 else "real"
        out.append(dict(id=str(i), label=lab, group_id=f"g{i // 4}", generator_or_tool="gen" if lab == "ai" else "",
                        path=f"{i}.x", score=float(np.clip(rng.normal(0.7 if lab == "ai" else 0.3, 0.15), 0, 1))))
    out[0]["score"] = None  # e.g. too short: counted as not judged, never silently dropped
    return out


def test_report_counts_and_metrics():
    out = E.report(rows(), 0.5, 0.05)
    assert out["n"] == 40 and out["n_not_judged"] == 1 and out["n_judged"] == 39
    assert 0.8 < out["auc"] <= 1 and out["auc_ci"][0] <= out["auc"] <= out["auc_ci"][1]
    assert set(out["at_threshold"]) >= {"fpr", "recall", "precision", "accuracy"}
    assert out["recall_per_generator"]["gen"]["n"] == 20 and len(out["worst_10"]) == 10


def test_evaluation_refuses_without_approval(monkeypatch, tmp_path):
    import dataset
    monkeypatch.setattr(E, "require_approval", lambda: dataset.require_approval(tmp_path / "m.csv", tmp_path / "none.txt"))
    with pytest.raises(SystemExit, match="not approved"):
        E.main(["voice"])


def test_image_conditions_remove_size_and_go_through_screen_capture():
    from PIL import Image
    big = Image.new("RGB", (2048, 1024), (30, 120, 200))
    m = E.matched(big)
    assert max(m.size) == 512
    show = E.ScreenShow()
    cap = show(Image.new("RGB", (300, 200), (200, 40, 40)))
    show.root.destroy()
    px = np.asarray(cap).reshape(-1, 3).mean(0)
    assert cap.size == (300, 200) and abs(px[0] - 200) < 15 and abs(px[1] - 40) < 15  # we captured what we showed
