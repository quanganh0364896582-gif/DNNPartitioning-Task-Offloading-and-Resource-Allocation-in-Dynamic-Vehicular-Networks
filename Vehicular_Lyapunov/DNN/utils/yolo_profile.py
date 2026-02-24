import yaml
import os


def load_profile():

    yaml_path = os.path.join("cfg", "yolo11n.yaml")

    with open(yaml_path, "r") as f:
        model_cfg = yaml.safe_load(f)

    layers = model_cfg["backbone"] + model_cfg["head"]

    flops_list = []
    size_list = []

    cin = 3
    w = 640
    h = 640

    for layer in layers:

        _, repeats, module, args = layer

        for _ in range(repeats):

            if module == "Conv":

                cout = args[0]
                k = args[1]
                stride = args[2]

                flops = 2 * cin * k * k * cout * w * h
                flops_list.append(flops)

                w = w // stride
                h = h // stride

                size_mb = cin * w * h * 4 / (1024 * 1024)
                size_list.append(size_mb)

                cin = cout

            else:
                flops_list.append(0)
                size_list.append(cin * w * h * 4 / (1024 * 1024))

    return flops_list, size_list