"""Run inside a dedicated Alpamayo process. Never patch a shared NVIDIA installation."""

import json
import math
import os
import site
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path


class Navigation:
    """One process per rollout, with distance measured from the first policy call."""

    def __init__(self, request):
        self.request = request
        self.previous = None
        self.meters = 0.0
        self.step = 0

    def next(self, sample):
        point = (sample.pose.vec.x, sample.pose.vec.y)
        if self.previous is not None:
            self.meters += math.dist(self.previous, point)
        self.previous = point
        req = self.request
        text = req["navigation"]
        if req["distance"] is not None:
            text = text.replace("{distance}", str(max(0, round(req["distance"] - self.meters))))
        row = {
            "text": text,
            "timestamp_us": int(sample.timestamp_us),
            "seed": req["seed"] + self.step,
            "meters": self.meters,
        }
        self.step += 1
        return row


def install_edge(ids, registry):
    from alpamayo2_edge import chat_template, sample
    from alpasim_driver.models import alpamayo2_edge_model as edge

    class Edge(edge.Alpamayo2EdgeModel):
        CAMERA_IDS = tuple(ids)

        @classmethod
        def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
            if (
                tuple(camera_ids) != cls.CAMERA_IDS
                or context_length != cls.CONTEXT_LENGTH
                or output_frequency_hz != cls.OUTPUT_FREQUENCY_HZ
            ):
                raise ValueError("Edge needs the selected cameras and 21 frames at 10 Hz")
            if (
                model_cfg.cfg_guidance_weight is not None
                or model_cfg.diffusion_expert_cuda_graph
                or model_cfg.trajectory_candidate_microbatch_size is not None
                or model_cfg.image_decode_device != "cpu"
            ):
                raise ValueError("Use the eager Edge preset with CPU image decoding")
            return cls(model_cfg, device)

    # The SDK captures this dictionary as a default argument. Keep its temporal checks.
    counts = {i: sample.CAMERA_FRAME_COUNTS[i] for i in ids.values()}
    if counts != {i: 5 if i == 1 else 3 for i in ids.values()}:
        raise ValueError(f"Incompatible Edge frame layout: {counts}")
    sample.CAMERA_FRAME_COUNTS.clear()
    sample.CAMERA_FRAME_COUNTS.update(counts)
    edge.CAMERA_NAME_TO_INDEX.update(ids)
    if len(ids) == 3:
        chat_template.CAMERA_DISPLAY_NAMES.update({3: "Left camera", 5: "Right camera"})
    registry.get("alpamayo2_edge").from_config = Edge.from_config
    return Edge


def install_super(ids, instruction):
    import numpy as np
    from alpamayo2_super.chat_template.conversation import build_conversation
    from alpasim_driver.models import alpamayo2_model as sup
    from PIL import Image

    sup.CAMERA_NAME_TO_INDEX.update(ids)
    processor = None

    def views(self, camera_images):
        order = self._sorted_camera_ids()
        if order != sorted(ids, key=ids.get):
            raise ValueError(f"Unexpected camera order: {order}")
        # The front and side images have different aspect ratios. Avoid stacking them.
        return [
            [Image.fromarray(np.asarray(img)).convert("RGB") for _, img in camera_images[key]]
            for key in order
        ]

    def prepare(data, model_config, tokenizer):
        nonlocal processor
        if processor is None:
            processor = sup.helper.get_processor(tokenizer, model_config)
        nav = instruction.get()
        messages = build_conversation(
            data=dict(data, nav_text=[nav]),
            num_tokens_per_history_traj=model_config.tokens_per_history_traj,
            num_tokens_per_future_traj=model_config.tokens_per_future_traj,
            components_order=["image", "traj_history", "nav_instruction", "prompt"],
            components_prompt=["cot", "traj_future"],
            generation_mode=True,
            include_camera_ids=model_config.include_camera_ids,
            camera_ids=data["camera_indices"],
            include_frame_nums=model_config.frame_label == "frame_num",
        )
        if messages[-1]["role"] == "assistant" and not messages[-1]["content"]:
            messages = messages[:-1]
        prefix = messages[-1]["role"] == "assistant" and bool(messages[-1]["content"])
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not prefix,
            add_vision_id=False,
            continue_final_message=prefix,
        )
        frames = [im for view in data["image_frames"] for im in view]
        tokens = dict(
            processor(text=text, images=frames, videos=None, padding=False, return_tensors="pt")
        )
        if (
            tokens["input_ids"].shape[0] != 1
            or tokens["image_grid_thw"].shape[0] != len(frames)
            or len(frames) != len(ids) * 4
        ):
            raise ValueError("Super expects four frames per selected camera")
        if text.count(nav) != 1 or nav not in tokenizer.decode(
            tokens["input_ids"][0].tolist(), skip_special_tokens=False
        ):
            raise ValueError("Super navigation did not reach the tokenized prompt")
        return {
            "tokenized_data": tokens,
            "ego_history_xyz": data["ego_history_xyz"],
            "ego_history_rot": data["ego_history_rot"],
        }

    sup.Alpamayo2Model._preprocess_images = views
    sup.helper.prepare_model_inputs = prepare
    return sup.Alpamayo2Model


def main():
    # Add the simulation libraries after the model's Torch and Transformers packages.
    site.addsitedir(os.environ["SIMULATION_LIB"])
    from alpasim_driver.main import NavigationInstruction, model_registry
    from alpasim_driver.main import main as serve

    request = json.loads(Path(os.environ["ROLLOUT_REQUEST"]).read_text())
    if request["model"] == "edge":
        from alpamayo2_edge.checkpoint import validate_checkpoint

        validate_checkpoint(Path(request["environment"]["edge_weights"]))
    ids = request["camera_ids"]
    instruction = ContextVar("instruction")
    model = (
        install_edge(ids, model_registry)
        if request["model"] == "edge"
        else install_super(ids, instruction)
    )
    if request["model"] == "super" and model_registry.get("alpamayo2") is not model:
        raise RuntimeError("Super model is not registered in this AlpaSim environment")
    original = model.predict
    nav = Navigation(request)

    def predict(self, prediction_input):
        row = nav.next(prediction_input.ego_pose_history[-1])
        value = replace(
            prediction_input,
            inference_seed=row["seed"],
            navigation=NavigationInstruction(instruction_text=row["text"]),
        )
        token = instruction.set(row["text"])
        try:
            prediction = original(self, value)
            row["points"] = len(prediction.waypoint_timestamps_us)
            with (Path(request["output"]) / "navigation.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
            return prediction
        finally:
            instruction.reset(token)

    model.predict = predict
    serve()


if __name__ == "__main__":
    main()
