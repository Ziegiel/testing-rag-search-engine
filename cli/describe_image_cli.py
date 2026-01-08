import argparse
from lib.describe_image import analyze_image


def main():
    parser = argparse.ArgumentParser(description="Image Description CLI")
    parser.add_argument("--image", type=str, help="Path to the image file")
    parser.add_argument("--query", type=str, help="Query to rewrite based on the image")


    args = parser.parse_args()

    response = analyze_image(args.image, args.query)

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")

if __name__ == "__main__":
    main()