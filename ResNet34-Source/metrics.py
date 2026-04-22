import torch


# def compute_metrics(pred, gt):
#
#     pred = pred.cpu()
#     gt = gt.cpu()
#
#     mae = torch.mean(torch.abs(pred - gt))
#
#     mse = torch.mean((pred - gt) ** 2)
#
#     mape = torch.mean(torch.abs((pred - gt) / gt)) * 100
#
#     r2 = 1 - torch.sum((pred - gt) ** 2) / torch.sum((gt - torch.mean(gt)) ** 2)
#
#     return mae.item(), mse.item(), mape.item(), r2.item()

# def compute_metrics(pred, gt):
#
#     mae = torch.mean(torch.abs(pred - gt))
#
#     mse = torch.mean((pred - gt) ** 2)
#
#     mape = torch.mean(
#         torch.abs((pred - gt) / (gt + 1e-6))
#     ) * 100
#
#     ss_res = torch.sum((gt - pred) ** 2)
#
#     ss_tot = torch.sum(
#         (gt - torch.mean(gt)) ** 2
#     )
#
#     r2 = 1 - ss_res / (ss_tot + 1e-6)
#
#     return mae, mse, mape, r2

# def compute_metrics(pred, gt):
#
#     mae = torch.mean(torch.abs(pred - gt), dim=0)
#
#     mse = torch.mean((pred - gt) ** 2, dim=0)
#
#     mape = torch.mean(
#         torch.abs((pred - gt) / (gt + 1e-6)),
#         dim=0
#     ) * 100
#
#     ss_res = torch.sum((gt - pred) ** 2, dim=0)
#
#     ss_tot = torch.sum(
#         (gt - torch.mean(gt, dim=0)) ** 2,
#         dim=0
#     )
#
#     r2 = 1 - ss_res / (ss_tot + 1e-6)
#
#     return mae, mse, mape, r2

def compute_metrics(preds, labels):

    mae = torch.mean(torch.abs(preds - labels), dim=0)

    mse = torch.mean((preds - labels) ** 2, dim=0)

    mape = torch.mean(
        torch.abs((labels - preds) / (labels + 1e-6)),
        dim=0
    ) * 100

    mean_label = torch.mean(labels, dim=0)

    ss_tot = torch.sum((labels - mean_label) ** 2, dim=0)

    ss_res = torch.sum((labels - preds) ** 2, dim=0)

    r2 = 1 - ss_res / (ss_tot + 1e-6)

    return mae, mse, mape, r2