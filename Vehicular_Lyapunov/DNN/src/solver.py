import numpy as np
from .compute import ComputeModel


class LyapunovSolver:

    def __init__(self, flops, sizes, f_local, f_edge, bandwidth):

        self.flops = np.array(flops)
        self.sizes = np.array(sizes)
        self.L = len(flops)

        self.f_local = f_local
        self.f_edge = f_edge
        self.bandwidth = bandwidth

        self.V = 1e-9
        self.Q_loc = 1.0#0.0
        self.Q_edge = 1.0#0.0

        self.compute = ComputeModel()

    def solve(self):

        best_cost = float("inf")

        for phi in range(self.L + 1):

            local_flops = np.sum(self.flops[:phi])
            edge_flops = np.sum(self.flops[phi:])

            T_local = self.compute.local_time(local_flops, self.f_local)
            T_edge = self.compute.edge_time(edge_flops, self.f_edge)

            if phi < self.L:
                T_comm = self.compute.uplink_time(
                    self.sizes[phi],
                    self.bandwidth
                )
            else:
                T_comm = 0

            delay = T_comm + max(T_local, T_edge)

            cost = (
                self.V * delay
                + self.Q_loc * local_flops
                + self.Q_edge * edge_flops
            )

            if cost < best_cost:
                best_cost = cost

        return best_cost