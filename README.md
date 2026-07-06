# TicketMind

**QLoRA Fine-Tuned Customer Support Ticket Assistant**

TicketMind is a fine-tuned LLM system that automatically classifies incoming customer support tickets by category and intent, and drafts a first-response reply — helping support teams move faster without starting from a blank screen on every ticket.

## Overview

Support teams handle large volumes of tickets daily, and manually reading, categorizing, and drafting a reply for each one is slow. TicketMind fine-tunes a small open-source LLM (Qwen2.5-3B) using QLoRA to handle all three steps in a single model call: predict the ticket's category, predict its intent, and generate a suggested response — producing structured output ready for downstream automation or agent review.

## Features

- Fine-tuned **Qwen2.5-3B** using **QLoRA** (parameter-efficient fine-tuning)
- Predicts ticket **category**
- Predicts ticket **intent**
- Generates a **first-draft support response**
- Returns structured JSON output for easy integration
- Served via a **FastAPI** inference endpoint

## Model & Training

- **Base model:** Qwen2.5-3B
- **Fine-tuning method:** QLoRA (4-bit quantization + LoRA adapters) via Unsloth
- **Dataset:** 21K+ customer support ticket examples, including ticket text, category, intent, and resolution/response fields
- **Frameworks:** PyTorch, HuggingFace Transformers, PEFT

## Evaluation

Model evaluated on held-out ticket examples for category classification, intent prediction, and response generation quality.

Formal benchmark results (fine-tuned vs. zero-shot base model comparison, verified on a deduplicated held-out test set) are in progress — see **Future Work** below. An earlier evaluation pass showed abnormally high accuracy, traced to duplicate tickets present across the train/test split; re-evaluation on a properly deduplicated split is underway to report a trustworthy number.

## Tech Stack

- **Model training:** Python, PyTorch, HuggingFace Transformers, PEFT, Unsloth
- **Serving:** FastAPI

## Project Structure
