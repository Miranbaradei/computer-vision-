import os
from icrawler.builtin import BingImageCrawler


DATASET_QUERIES = {
    "safe": [
        "person standing safe distance",
        "person standing normal pose",
        "worker standing safely"
    ],
    "stop": [
        "person showing stop hand gesture",
        "stop hand gesture person",
        "open palm stop gesture"
    ],
    "hand_raised": [
        "person raising hand gesture",
        "raised hand gesture person",
        "worker raising hand"
    ],
    "danger": [
        "hand near machine danger",
        "worker hand near industrial machine",
        "person hand near robot arm danger"
    ]
}


IMAGES_PER_QUERY = 15


def download_images():
    os.makedirs("dataset", exist_ok=True)

    for class_name, queries in DATASET_QUERIES.items():
        class_dir = os.path.join("dataset", class_name)
        os.makedirs(class_dir, exist_ok=True)

        for i, query in enumerate(queries):
            save_dir = os.path.join(class_dir, f"raw_{i}")
            os.makedirs(save_dir, exist_ok=True)

            print(f"Downloading {IMAGES_PER_QUERY} images for class '{class_name}' using query: {query}")

            crawler = BingImageCrawler(
                storage={"root_dir": save_dir}
            )

            crawler.crawl(
                keyword=query,
                max_num=IMAGES_PER_QUERY
            )

    print("Done. Images downloaded inside dataset folder.")


if __name__ == "__main__":
    download_images()