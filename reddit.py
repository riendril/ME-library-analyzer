"""
Reddit Corpus Collector

Collects text from Reddit (AskReddit megathreads) and saves to a plain text file.
Targets ~1 million words (~5MB) while staying under 2GB download limit.

Requirements:
    pip install praw --break-system-packages

Usage:
    1. Create a Reddit app at https://www.reddit.com/prefs/apps
    2. Set your credentials in the script or as environment variables
    3. Run: python reddit_corpus_collector.py
"""

import sys
from typing import List, Tuple

import praw


def count_words(text: str) -> int:
    """
    Count words in a text string.

    >>> count_words("Hello world")
    2
    >>> count_words("")
    0
    >>> count_words("  multiple   spaces  ")
    2
    """
    return len(text.split())


def collect_reddit_corpus(
    client_id: str,
    client_secret: str,
    user_agent: str,
    target_words: int,
    output_file: str,
    subreddit_name: str,
) -> Tuple[int, int]:
    """
    Collect Reddit text corpus from specified subreddit.

    Returns tuple of (total_words, total_posts_processed).
    """
    reddit = praw.Reddit(
        client_id=client_id, client_secret=client_secret, user_agent=user_agent
    )

    subreddit = reddit.subreddit(subreddit_name)
    total_words = 0
    posts_processed = 0

    with open(output_file, "w", encoding="utf-8") as f:
        # Get top posts from the subreddit (these tend to be megathreads)
        print(f"Fetching posts from r/{subreddit_name}...")

        for submission in subreddit.top(time_filter="all", limit=50):
            if total_words >= target_words:
                break

            posts_processed += 1
            print(f"\nProcessing post {posts_processed}: {submission.title[:60]}...")
            print(f"  Comments: {submission.num_comments}")

            # Add post title
            if submission.title:
                f.write(submission.title + "\n\n")
                total_words += count_words(submission.title)

            # Add post body text if exists
            if submission.selftext:
                f.write(submission.selftext + "\n\n")
                total_words += count_words(submission.selftext)

            # Process comments
            submission.comments.replace_more(limit=32)

            comment_count = 0
            for comment in submission.comments.list():
                if total_words >= target_words:
                    break

                if hasattr(comment, "body") and comment.body:
                    # Skip deleted/removed comments
                    if comment.body in ["[deleted]", "[removed]"]:
                        continue

                    f.write(comment.body + "\n\n")
                    total_words += count_words(comment.body)
                    comment_count += 1

                    # Progress update every 100 comments
                    if comment_count % 100 == 0:
                        print(
                            f"    Processed {comment_count} comments, {total_words:,} words so far..."
                        )

            print(f"  Added {comment_count} comments from this post")
            print(f"  Total words so far: {total_words:,}")

            if total_words >= target_words:
                print(f"\n✓ Target reached!")
                break

    return total_words, posts_processed


def main():
    """Main execution function."""
    # ============================================
    # CONFIGURATION - UPDATE THESE VALUES
    # ============================================

    # Get your Reddit API credentials from https://www.reddit.com/prefs/apps
    # Create a "script" app and use the credentials here
    CLIENT_ID = ""
    CLIENT_SECRET = ""
    USER_AGENT = ""

    # Collection settings
    TARGET_WORDS = 1_000_000
    OUTPUT_FILE = "reddit_corpus.txt"
    SUBREDDIT = "AskReddit"

    # ============================================

    # Validation
    if CLIENT_ID == "YOUR_CLIENT_ID_HERE" or CLIENT_SECRET == "YOUR_CLIENT_SECRET_HERE":
        print("ERROR: Please set your Reddit API credentials in the script.")
        print("\nSteps to get credentials:")
        print("1. Go to https://www.reddit.com/prefs/apps")
        print("2. Click 'create another app...' at the bottom")
        print("3. Select 'script' as the app type")
        print("4. Fill in name and description (can be anything)")
        print("5. Set redirect uri to http://localhost:8080")
        print("6. Click 'create app'")
        print("7. Copy the client ID (under the app name) and secret")
        print("8. Update CLIENT_ID and CLIENT_SECRET in this script")
        sys.exit(1)

    print("=" * 60)
    print("Reddit Corpus Collector")
    print("=" * 60)
    print(f"Target: {TARGET_WORDS:,} words (~{TARGET_WORDS * 6 / 1_000_000:.1f}MB)")
    print(f"Subreddit: r/{SUBREDDIT}")
    print(f"Output: {OUTPUT_FILE}")
    print("=" * 60)

    try:
        total_words, posts_processed = collect_reddit_corpus(
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            user_agent=USER_AGENT,
            target_words=TARGET_WORDS,
            output_file=OUTPUT_FILE,
            subreddit_name=SUBREDDIT,
        )

        print("\n" + "=" * 60)
        print("Collection Complete!")
        print("=" * 60)
        print(f"Total words collected: {total_words:,}")
        print(f"Posts processed: {posts_processed}")
        print(f"Output file: {OUTPUT_FILE}")

        # Estimate file size
        import os

        file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
        print(f"File size: {file_size_mb:.2f} MB")

    except Exception as e:
        print(f"\nERROR: {e}")
        print("\nMake sure your Reddit API credentials are correct.")
        sys.exit(1)


if __name__ == "__main__":
    main()
