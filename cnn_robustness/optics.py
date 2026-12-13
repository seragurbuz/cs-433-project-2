"""Extra optical loss on measured power, separate from the simulated grating."""
import torch


def throughput(n, faces, angles):
    # Rows of the final axis are TE(0), TM(0), TE(10), TM(10), ...
    c = torch.cos(angles)
    ct = (1 - (torch.sin(angles)/n).square()).sqrt()
    rs = ((c - n*ct)/(c + n*ct)).square()
    rp = ((n*c - ct)/(n*c + ct)).square()
    power = 1 - torch.stack([rs, rp], -1).flatten(-2)
    return power**faces


def angles(device):
    return torch.deg2rad(torch.arange(0., 81., 10., device=device))
