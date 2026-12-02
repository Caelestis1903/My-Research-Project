"""FP64 symmetric ridge solve and numerical receipts."""
import math

import torch


@torch.no_grad()
def ridge_solve(C, b, rho_ridge):
    C, b = C.double(), b.double()
    asymmetry = float((C - C.T).abs().max())
    C = (C + C.T) * .5
    trace = float(torch.trace(C))
    if not torch.isfinite(C).all() or not torch.isfinite(b).all():
        raise FloatingPointError("Nonfinite CCT ridge input")
    eye = torch.eye(len(b), device=C.device, dtype=C.dtype)
    original = C + rho_ridge * eye
    matrix = original
    chol, info = torch.linalg.cholesky_ex(matrix)
    jitter = 0.
    if int(info) != 0:
        scale = max(1., abs(trace) / len(b))
        minimum = float(torch.linalg.eigvalsh(C)[0])
        if not -1e-10 * scale <= minimum < 0.:
            raise FloatingPointError(f"CCT ridge Cholesky failed, minimum covariance eigenvalue={minimum}")
        for multiplier in (1e-12, 1e-11, 1e-10):
            jitter = multiplier * scale
            matrix = original + jitter * eye
            chol, info = torch.linalg.cholesky_ex(matrix)
            if int(info) == 0:
                break
        if int(info) != 0:
            raise FloatingPointError("CCT ridge Cholesky failed at registered jitter limit")
    slope = torch.cholesky_solve(b[:, None], chol).squeeze(1)
    b_norm = float(b.norm())
    residual = float((matrix @ slope - b).norm()) / (b_norm + 1e-30)
    if not torch.isfinite(slope).all() or not math.isfinite(residual) or residual > 1e-8:
        raise FloatingPointError(f"CCT ridge solution residual={residual}")
    status = dict(solve_status="JITTER" if jitter else "OK", rho_requested=rho_ridge,
                  rho_effective=rho_ridge + jitter, jitter=jitter, residual=residual,
                  original_residual=float((original @ slope - b).norm()) / (b_norm + 1e-30),
                  trace=trace, covariance_asymmetry=asymmetry, b_norm=b_norm,
                  slope_norm=float(slope.norm()), slope_covariance=float(slope @ C @ slope))
    return slope, status
