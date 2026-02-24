class ComputeModel:

    def local_time(self, flops, f_local):
        return flops / f_local if flops > 0 else 0

    def edge_time(self, flops, f_edge):
        return flops / f_edge if flops > 0 else 0

    def uplink_time(self, data_mb, bandwidth):
        return data_mb / bandwidth