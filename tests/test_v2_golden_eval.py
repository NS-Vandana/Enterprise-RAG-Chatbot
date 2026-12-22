from evals.run_golden_eval import run_eval


def test_golden_eval_gates():
    metrics = run_eval()
    assert metrics["total_cases"] == 5
    assert metrics["citation_and_rbac_pass_rate"] == 1.0
    assert metrics["hybrid_rrf_top1_exact_code_hit"] == 1.0
