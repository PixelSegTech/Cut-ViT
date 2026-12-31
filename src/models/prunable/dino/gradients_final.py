import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from typing import Tuple, Union
from torch.utils.data import DataLoader

from src.models.prunable.base import PrunableModel


def SVD(embedding: torch.Tensor, k: int = 192) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perform low-rank SVD on a Gram matrix and return (basis, singular_values)."""
    q = min(k, min(embedding.shape))
    _, singular_values, Vt = torch.svd_lowrank(embedding, q=q, niter=1)
    return Vt, singular_values


def subspace_loss(VA: torch.Tensor, VB: torch.Tensor) -> torch.Tensor:
    k = VA.shape[1]
    M = VA.T @ VB
    sim = torch.norm(M, p="fro") ** 2
    return (2 * k - 2 * sim) / (2 * k)


def calculate_residual(teacher_SVD: torch.Tensor, embeddings_student_svd: torch.Tensor) -> torch.Tensor:
    feature_template = embeddings_student_svd @ teacher_SVD
    feature_template_res = feature_template @ teacher_SVD.T
    residual = embeddings_student_svd - feature_template_res
    return (residual ** 2).mean() / residual.numel()


def calculate_spatial_svd(embeddings: torch.Tensor, k: int = 192) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, C = embeddings.shape
    svd_spatial = embeddings.permute(1, 0, 2).contiguous().reshape(T, B * C)
    spatial_gram = svd_spatial @ svd_spatial.T  # T x T
    basis, singular_values = SVD(spatial_gram, k=k)
    return basis, singular_values


def calculate_channel_svd(embeddings: torch.Tensor, k: int = 192) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, C = embeddings.shape
    svd_channel = embeddings.permute(2, 1, 0).contiguous().reshape(C, T * B)
    channel_gram = svd_channel @ svd_channel.T  # C x C
    basis, singular_values = SVD(channel_gram, k=k)
    return basis, singular_values


def calculate_spectral_entropy(singular_values: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute spectral entropy from singular values of a Gram matrix (Section 3.4, Eq. 11-12):
        p_i = sigma_i / sum_k(sigma_k)
        H   = -sum_i p_i * log(p_i)
    """
    s = singular_values.float().clamp(min=0.0)
    p = s / (s.sum() + eps)
    entropy = -(p * torch.log(p.clamp(min=eps))).sum()
    return entropy


def calculate_spectral_entropy_weights(
    spatial_singular_values: torch.Tensor,
    channel_singular_values: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute task-adaptive spatial and channel weights via spectral entropy (Section 3.4, Eq. 14):
        w_spatial = H(S_t) / (H(S_t) + H(C_t))
        w_channel = H(C_t) / (H(S_t) + H(C_t))
    """
    h_spatial = calculate_spectral_entropy(spatial_singular_values, eps=eps)
    h_channel = calculate_spectral_entropy(channel_singular_values, eps=eps)
    denom = h_spatial + h_channel + eps
    w_spatial = h_spatial / denom
    w_channel = h_channel / denom
    return w_spatial, w_channel, h_spatial, h_channel


def subspace_residual(
    teacher_SVD: torch.Tensor,
    student_SVD: torch.Tensor,
    student_features: torch.Tensor,
) -> torch.Tensor:
    residual_loss = calculate_residual(teacher_SVD, student_features) * 0.005
    loss_mse_SVD = subspace_loss(student_SVD, teacher_SVD) * 0.005
    return (residual_loss + loss_mse_SVD) / 2.0


def estimate_dino_gradients(
    student: Union[nn.Module, PrunableModel],
    teacher: Union[nn.Module, PrunableModel],
    device: torch.device,
    data_loader: DataLoader,
    estimation_epochs: int = 1,
    skip_same_view: bool = True,
    svd_k: int = 192,
    use_spectral_entropy: bool = True,
):
    student.zero_grad()

    for _ in range(estimation_epochs):
        for images in tqdm(data_loader):
            images = images.to(device)

            with torch.no_grad():
                teacher_embeddings = teacher.get_intermediate_layers(images)[-1]
                teacher_SVD_spatial, teacher_S_spatial = calculate_spatial_svd(teacher_embeddings, k=svd_k)
                teacher_SVD_channel, teacher_S_channel = calculate_channel_svd(teacher_embeddings, k=svd_k)

                if use_spectral_entropy:
                    w_spatial, w_channel, h_spatial, h_channel = calculate_spectral_entropy_weights(
                        teacher_S_spatial,
                        teacher_S_channel,
                    )
                else:
                    w_spatial = torch.tensor(1.0, device=device)
                    w_channel = torch.tensor(1.0, device=device)
                    h_spatial = torch.tensor(0.0, device=device)
                    h_channel = torch.tensor(0.0, device=device)

            student_embeddings = student.get_intermediate_layers(images)[-1]
            B, T, C = student_embeddings.shape
            student_SVD_spatial, _ = calculate_spatial_svd(student_embeddings, k=svd_k)
            student_SVD_channel, _ = calculate_channel_svd(student_embeddings, k=svd_k)

            spatial_loss = subspace_residual(
                teacher_SVD_spatial,
                student_SVD_spatial,
                student_embeddings.permute(0, 2, 1).contiguous().reshape(B * C, T),
            )
            channel_loss = subspace_residual(
                teacher_SVD_channel,
                student_SVD_channel,
                student_embeddings.contiguous().reshape(B * T, C),
            )

            # Eq. 13: L_basis^all = w^spatial * L_basis^spatial + w^channel * L_basis^channel
            subspace_all_loss = w_spatial * spatial_loss + w_channel * channel_loss

            cos_sim = F.cosine_similarity(student_embeddings, teacher_embeddings, dim=-1)
            loss_cos_sim = 1.0 - cos_sim.mean()

            print(
                f"特征对齐损失: {loss_cos_sim.item():.6f} | "
                f"空间子空间损失: {spatial_loss.item():.6f} (H_s={h_spatial.item():.4f}, w_s={w_spatial.item():.4f}) | "
                f"通道子空间损失: {channel_loss.item():.6f} (H_c={h_channel.item():.4f}, w_c={w_channel.item():.4f})"
            )

            loss = loss_cos_sim + subspace_all_loss
            loss.backward()
