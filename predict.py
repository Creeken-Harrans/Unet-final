import glob
import os

import cv2
import numpy as np
import torch

from unet_model import build_model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(n_channels=1, n_classes=1)
    net.to(device=device)
    net.load_state_dict(torch.load("best_model.pth", map_location=device))
    net.eval()

    test_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Deep-Learning-master",
        "Deep-Learning-master",
        "Pytorch-Seg",
        "lesson-2",
        "data",
        "test",
    )
    tests_path = glob.glob(os.path.join(test_dir, "*.png"))
    print("测试图片数量:", len(tests_path))
    if len(tests_path) == 0:
        raise RuntimeError(f"在 {os.path.abspath(test_dir)} 下没有找到任何 .png 图片")

    for test_path in tests_path:
        print("正在处理:", test_path)
        result_dir = os.path.join(os.getcwd(), "result")
        os.makedirs(result_dir, exist_ok=True)

        file_name = os.path.basename(test_path)
        name_without_ext = os.path.splitext(file_name)[0]
        save_res_path = os.path.join(result_dir, name_without_ext + "_res.png")

        img = cv2.imread(test_path)
        if img is None:
            raise RuntimeError(f"无法读取图片: {test_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img.astype(np.float32) / 255.0
        img = img.reshape(1, 1, img.shape[0], img.shape[1])
        img_tensor = torch.from_numpy(img).to(device=device, dtype=torch.float32)

        with torch.no_grad():
            pred = torch.sigmoid(net(img_tensor))

        pred = pred.cpu().numpy()[0, 0]
        pred_bin = (pred >= 0.5).astype(np.uint8) * 255
        cv2.imwrite(save_res_path, pred_bin)
        print("已保存结果:", save_res_path)
