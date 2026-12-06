
from datasets import load_dataset

def main():
    print("=" * 60)
    print("       AG NEWS DATASET LOADING")
    print("=" * 60)

    print("\nDownloading AG News dataset...")

    try:
        # Load the AG News dataset from Hugging Face
        dataset = load_dataset("fancyzhx/ag_news")

        print("\nDataset downloaded successfully!")

        # Display dataset information
        print("\nDataset information:")
        print(dataset)

        # Display dataset sizes
        print("\nTraining samples:", len(dataset["train"]))
        print("Testing samples:", len(dataset["test"]))

        # Display category names
        labels = dataset["train"].features["label"].names

        print("\nNews categories:")

        for i, label in enumerate(labels):
            print(f"{i}: {label}")

        # Display sample articles
        print("\n" + "=" * 60)
        print("SAMPLE NEWS ARTICLES")
        print("=" * 60)

        for i in range(5):
            sample = dataset["train"][i]

            print(f"\nSample {i + 1}")
            print("Text:", sample["text"])
            print("Label:", labels[sample["label"]])

        # Save dataset locally
        print("\nSaving dataset to local disk...")

        dataset.save_to_disk("../dataset/ag_news")

        print("\nDataset saved successfully!")
        print("Location: AG_News_CNN/dataset/ag_news")

    except Exception as error:
        print("\nDATASET LOADING FAILED!")
        print("Error:", error)
        raise

    print("\n" + "=" * 60)
    print("       DATASET LOADING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
