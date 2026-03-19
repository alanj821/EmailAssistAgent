"""
Email Extractor - Reads a local Outlook PST file, extracts emails,
saves to CSV, and indexes into a ChromaDB vector store for triage agent retrieval.

Designed to serve as Phase 1 of an MCP server tool agent pipeline.
"""

import csv
import json
import os
import sys
import time
import logging
import glob
import hashlib
import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from aspose.email.storage.pst import PersonalStorage
from dotenv import load_dotenv

load_dotenv()

PST_INPUT_DIR = os.getenv("PST_INPUT_DIR", "input")
OUTLOOK_FOLDER = os.getenv("OUTLOOK_FOLDER", "Inbox")
MAX_EMAILS = int(os.getenv("MAX_EMAILS", "0"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output")
OUTPUT_FILE = os.getenv("OUTPUT_FILE", "emails_output.csv")
INCLUDE_SUBFOLDERS = os.getenv("INCLUDE_SUBFOLDERS", "true").lower() == "true"
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vector_store")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# CSV column order
FIELDNAMES = [
    "message_id", "folder", "subject", "sender_name", "sender_email",
    "to", "cc", "received_time", "is_read", "has_attachments",
    "attachment_names", "categories", "conversation_topic", "body_text",
]


def find_pst_file():
    """Find the PST file in the input directory."""
    input_dir = os.path.join(SCRIPT_DIR, PST_INPUT_DIR)

    if not os.path.isdir(input_dir):
        log.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    pst_files = glob.glob(os.path.join(input_dir, "*.pst"))
    pst_files = [f for f in pst_files if not os.path.basename(f).startswith("~")]

    if not pst_files:
        log.error(f"No .pst files found in {input_dir}")
        sys.exit(1)

    if len(pst_files) > 1:
        log.warning(f"Multiple PST files found, using first: {os.path.basename(pst_files[0])}")

    return pst_files[0]


def open_pst(pst_path):
    """Open a PST file."""
    log.info(f"Opening PST: {os.path.basename(pst_path)}")
    try:
        pst = PersonalStorage.from_file(pst_path)
        log.info("PST opened successfully.")
        return pst
    except Exception as e:
        log.error(f"Failed to open PST file: {e}")
        sys.exit(1)


def find_folder(pst, folder_name):
    """Find a folder by name in the PST, searching recursively."""
    root = pst.root_folder

    for sub in root.get_sub_folders():
        if sub.display_name.lower() == folder_name.lower():
            return sub
        for sub2 in sub.get_sub_folders():
            if sub2.display_name.lower() == folder_name.lower():
                return sub2

    log.error(f"Folder '{folder_name}' not found. Available folders:")
    for sub in root.get_sub_folders():
        log.error(f"  {sub.display_name} ({sub.content_count} items)")
        for sub2 in sub.get_sub_folders():
            log.error(f"    {sub2.display_name} ({sub2.content_count} items)")
    sys.exit(1)


def extract_emails_from_folder(pst, folder, max_items=None):
    """Extract emails from a single PST folder."""
    emails = []
    messages = folder.get_contents()

    for msg_info in messages:
        if max_items and len(emails) >= max_items:
            break

        try:
            msg = pst.extract_message(msg_info)

            # Use internet_message_id as unique ID, fall back to hash
            msg_id = msg.internet_message_id or hashlib.sha256(
                f"{msg.subject}{msg.delivery_time}".encode()
            ).hexdigest()[:16]

            email_data = {
                "message_id": msg_id,
                "folder": folder.display_name,
                "subject": msg.subject or "(No Subject)",
                "sender_name": msg.sender_name or "",
                "sender_email": msg.sender_smtp_address or msg.sender_email_address or "",
                "to": msg.display_to or "",
                "cc": msg.display_cc or "",
                "received_time": str(msg.delivery_time) if msg.delivery_time else "",
                "is_read": "READ" in str(msg.flags),
                "has_attachments": len(msg.attachments) > 0,
                "attachment_names": "; ".join(
                    (a.display_name or a.long_file_name or "")
                    for a in msg.attachments
                ),
                "categories": msg.categories or "",
                "conversation_topic": msg.conversation_topic or "",
                "body_text": msg.body or "",
            }
            emails.append(email_data)
            log.debug(f"  [{len(emails)}] {email_data['subject'][:80]}")

        except Exception as e:
            log.warning(f"  Skipping message in {folder.display_name}: {e}")
            continue

    return emails


def collect_subfolders(folder):
    """Recursively collect a folder and all its subfolders."""
    folders = [folder]
    for sub in folder.get_sub_folders():
        folders.extend(collect_subfolders(sub))
    return folders


def save_csv(emails, output_dir, filename):
    """Write extracted emails to CSV."""
    out_dir = os.path.join(SCRIPT_DIR, output_dir)
    os.makedirs(out_dir, exist_ok=True)
    filepath = os.path.join(out_dir, filename)

    if not emails:
        log.warning("No emails to save.")
        return filepath

    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for email in emails:
            writer.writerow(email)

    log.info(f"Saved {len(emails)} emails to {filepath}")
    return filepath


def build_vector_store(emails):
    """
    Build a local TF-IDF vector store for semantic search by the triage agent.
    Fully offline — no model downloads, no network access needed.

    Saves:
      vector_store/vectorizer.pkl  — fitted TF-IDF model
      vector_store/embeddings.pkl  — TF-IDF matrix
      vector_store/index.json      — email metadata keyed by index position
    """
    store_path = os.path.join(SCRIPT_DIR, VECTOR_STORE_DIR)
    os.makedirs(store_path, exist_ok=True)

    # Build documents: subject weighted 3x + body for better subject matching
    documents = []
    index_data = []

    for email in emails:
        subject = email["subject"] or ""
        body = email["body_text"] or ""
        doc = f"{subject} {subject} {subject} {body}"
        if not doc.strip():
            continue
        documents.append(doc)
        index_data.append({
            "message_id": email["message_id"],
            "folder": email["folder"],
            "subject": email["subject"],
            "sender_name": email["sender_name"],
            "sender_email": email["sender_email"],
            "to": email["to"],
            "cc": email["cc"],
            "received_time": email["received_time"],
            "is_read": email["is_read"],
            "has_attachments": email["has_attachments"],
            "categories": str(email["categories"]),
        })

    if not documents:
        log.warning("No documents to index.")
        return

    log.info(f"Building TF-IDF vectors for {len(documents)} emails...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Save artifacts
    with open(os.path.join(store_path, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(store_path, "embeddings.pkl"), "wb") as f:
        pickle.dump(tfidf_matrix, f)
    with open(os.path.join(store_path, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2, ensure_ascii=False)

    log.info(f"Vector store saved to {store_path} ({len(documents)} docs, {tfidf_matrix.shape[1]} features)")


def query_vector_store(query, top_k=10):
    """
    Query the vector store — returns the top_k most relevant email metadata.
    Intended for use by the triage agent.
    """
    store_path = os.path.join(SCRIPT_DIR, VECTOR_STORE_DIR)

    with open(os.path.join(store_path, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(store_path, "embeddings.pkl"), "rb") as f:
        tfidf_matrix = pickle.load(f)
    with open(os.path.join(store_path, "index.json"), "r", encoding="utf-8") as f:
        index_data = json.load(f)

    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            result = index_data[idx].copy()
            result["relevance_score"] = round(float(scores[idx]), 4)
            results.append(result)

    return results


def run():
    """Main entry point — extract, save CSV, index to vector store."""
    log.info("=== EmailAssist Extractor starting ===")

    pst_path = find_pst_file()
    pst = open_pst(pst_path)

    log.info(f"Resolving folder: {OUTLOOK_FOLDER}")
    folder = find_folder(pst, OUTLOOK_FOLDER)
    log.info(f"Folder: {folder.display_name} ({folder.content_count} items)")

    if INCLUDE_SUBFOLDERS:
        folders = collect_subfolders(folder)
        total = sum(f.content_count for f in folders)
        log.info(f"Including subfolders: {len(folders)} folders, {total} total items")
    else:
        folders = [folder]

    limit = MAX_EMAILS if MAX_EMAILS > 0 else None
    emails = []
    t_start = time.time()

    for f in folders:
        if limit and len(emails) >= limit:
            break
        remaining = (limit - len(emails)) if limit else None
        if f.content_count == 0:
            continue
        log.info(f"Extracting from: {f.display_name} ({f.content_count} items)")
        emails.extend(extract_emails_from_folder(pst, f, max_items=remaining))

    elapsed = time.time() - t_start
    log.info(f"Extraction complete: {len(emails)} emails in {elapsed:.1f}s")

    # Save CSV to output/
    save_csv(emails, OUTPUT_DIR, OUTPUT_FILE)

    # Build vector store for triage agent
    build_vector_store(emails)

    del pst
    return emails


if __name__ == "__main__":
    run()
