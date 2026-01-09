import argparse

from lib.multimodal_search import verify_image_embedding, image_search_command

def main():
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    image_parser = subparsers.add_parser("verify_image_embedding", help="Verify image embedding")
    image_parser.add_argument("image_path", type=str, help="Path to the image file")

    multimodal_search_parser = subparsers.add_parser("image_search", help="Search using an image")
    multimodal_search_parser.add_argument("image_path", type=str, help="Path to the image file")
    
    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            embedding = verify_image_embedding(args.image_path)
            print(f"Embedding shape: {embedding.shape[0]} dimensions")

        case "image_search":
            results = image_search_command(args.image_path)
            for idx, result in enumerate(results, start=1):
                print(f"{idx}. {result['title']} (similarity: {result['similarity']:.3f})")
                print(f"{result['content'][:100]}...\n")

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
