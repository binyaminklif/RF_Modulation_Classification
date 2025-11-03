
from src.train_model_wsnr import train_model_wsnr
from src.evaluate_model_wsnr import evaluate_model_wsnr

def main():
    # train model
    model, encoder = train_model_wsnr(
        path="data/RML2016.10a_dict.pkl",
        num_classes=11,
        epochs=20,
        batch_size=64
    )

    # save model
    model.save("model/saved_model_with_snr.keras")

    # evaluate
    evaluate_model_wsnr(
        model_path="saved_model_with_snr.keras",
        data_path="data/RML2016.10a_dict.pkl"
    )

if __name__ == '__main__':
    main()
