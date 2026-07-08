from ultralytics import YOLO


def main():

    model = YOLO("yolo11n.pt")

    model.train(
        data="temp_dataset/data.yaml",
        epochs=5,
        imgsz=640,
        batch=4,
        workers=2,
        device="cpu",
        project="runs",
        name="bdd100k_yolo11n",
        pretrained=True,
        cache=False,
        verbose=True
    )


if __name__ == "__main__":
    main()  