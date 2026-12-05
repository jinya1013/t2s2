# ref:
# - https://github.com/p1atdev/LECO/blob/main/train_util.py


def get_module_name_type(find_module_name):
    if find_module_name == "unet_ca":
        module_type = "Linear"
        module_name = "attn2"

    elif find_module_name == "unet_ca_kv":
        module_type = "Linear"
        module_name = "attn2"

    elif find_module_name == "unet_ca_v":
        module_type = "Linear"
        module_name = "attn2"

    elif find_module_name == "unet_ca_out":
        module_type = "Linear"
        module_name = "attn2"

    elif find_module_name == "unet_sa_out":
        module_type = "Linear"
        module_name = "attn1"

    elif find_module_name == "unet_sa":
        module_type = "Linear"
        module_name = "attn1"

    elif find_module_name == "unet_conv2d":
        module_type = "Conv2d"
        module_name = "conv2d"

    elif find_module_name == "unet_misc":
        module_type = "Linear"
        module_name = "misc"

    elif find_module_name == "te_attn":
        module_type = "Linear"
        module_name = "self_attn"

    else:
        module_type = "Linear"
        module_name = "mlp.fc"

    return module_name, module_type


def get_modules_list(unet, text_encoder, find_module_name, module_name, module_type):
    org_modules = dict()
    module_name_list = []

    if find_module_name == "unet_ca_out":
        for n, m in unet.named_modules():
            if m.__class__.__name__ == module_type:
                if module_name + ".to_out" in n:
                    module_name_list.append(n)
                    org_modules[n] = m

    elif find_module_name == "unet_ca_kv":
        for n, m in unet.named_modules():
            if m.__class__.__name__ == module_type:
                if (module_name + ".to_k" in n) or (module_name + ".to_v" in n):
                    module_name_list.append(n)
                    org_modules[n] = m

    elif find_module_name == "unet_ca_v":
        for n, m in unet.named_modules():
            if m.__class__.__name__ == module_type:
                if module_name + ".to_v" in n:
                    module_name_list.append(n)
                    org_modules[n] = m

    elif find_module_name == "unet_sa_out":
        for n, m in unet.named_modules():
            if m.__class__.__name__ == module_type:
                if module_name + ".to_out" in n:
                    module_name_list.append(n)
                    org_modules[n] = m

    elif "unet" in find_module_name:
        for n, m in unet.named_modules():
            if m.__class__.__name__ == module_type:
                if module_name == "misc":
                    if ("attn1" not in n) and ("attn2" not in n):
                        module_name_list.append(n)
                        org_modules[n] = m

                elif (module_name == "attn1") or (module_name == "attn2"):
                    if module_name in n:
                        module_name_list.append(n)
                        org_modules[n] = m

                else:
                    module_name_list.append(n)
                    org_modules[n] = m

    else:
        for n, m in text_encoder.named_modules():
            if m.__class__.__name__ == module_type:
                if module_name in n:
                    module_name_list.append(n)
                    org_modules[n] = m

    return org_modules, module_name_list
