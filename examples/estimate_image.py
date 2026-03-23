import argparse

import cv2

from lib import DPTDepthEstimator, DepthEstimatorConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate depth map for one image")
    parser.add_argument("image_path", help="Path to an image file")
    parser.add_argument("--model-id", default="Intel/dpt-large")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--output", default="depth_output.png", help="Where to save depth colormap")
    args = parser.parse_args()

    frame = cv2.imread(args.image_path)
    if frame is None:
        raise ValueError(f"Could not read image: {args.image_path}")

    estimator = DPTDepthEstimator(DepthEstimatorConfig(model_id=args.model_id, device=args.device))
    depth = estimator.estimate(frame)
    colormap = estimator.depth_to_colormap(depth.depth_map)
    cv2.imwrite(args.output, colormap)

    print(f"min={depth.min_depth:.4f} max={depth.max_depth:.4f} mean={depth.mean_depth:.4f}")
    print(f"depth visualization saved at: {args.output}")


if __name__ == "__main__":
    main()
