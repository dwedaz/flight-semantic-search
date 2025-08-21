#!/usr/bin/env python3
"""
Multi-Intent Training Data Generator

This script creates additional intent categories from the existing book_flight data
and adds common customer service intents to create a more realistic multi-intent dataset.

Usage:
  python generate_multi_intent.py --language=id
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any
import argparse

def create_additional_intents(language: str = "id") -> List[Dict[str, Any]]:
    """Create additional intent categories with sample data."""
    
    if language == "id":
        intents_data = [
            # Greeting intents
            *[{"text": text.lower(), "intent": "greeting", "entities": {}} for text in [
                "Halo", "Hi", "Selamat pagi", "Selamat siang", "Selamat sore", 
                "Selamat malam", "Hai", "Halo, selamat pagi", "Good morning",
                "Halo, ada yang bisa saya bantu?", "Permisi", "Excuse me",
                "Selamat datang", "Halo admin", "Hi there"
            ]],
            
            # Help/Support intents
            *[{"text": text.lower(), "intent": "help", "entities": {}} for text in [
                "Bantuan", "Tolong", "Help", "Bisa bantu saya?", "Saya butuh bantuan",
                "Cara pesan tiket", "Bagaimana cara booking?", "Panduan pemesanan",
                "Saya tidak tahu cara order", "Gimana cara pakai aplikasi ini?",
                "Bisa dijelaskan cara booking tiket?", "Tutorial pemesanan",
                "Cara bayar tiket", "Metode pembayaran apa saja?", "Support"
            ]],
            
            # Cancel/Refund intents
            *[{"text": text.lower(), "intent": "cancel", "entities": {}} for text in [
                "Batal pesanan", "Cancel booking", "Refund tiket", "Mau cancel",
                "Batalkan pemesanan saya", "Saya ingin membatalkan tiket",
                "Cancel order", "Pengembalian uang", "Refund", "Batal",
                "Gimana cara cancel tiket?", "Proses pembatalan", "Batal transaksi",
                "Saya mau cancel booking saya", "Cara refund tiket"
            ]],
            
            # Check status intents  
            *[{"text": text.lower(), "intent": "check_status", "entities": {}} for text in [
                "Cek status", "Status penerbangan", "Cek booking", "Status pesanan",
                "Dimana tiket saya?", "Booking saya sudah confirm?", "Check status",
                "Status pembayaran", "Apakah tiket sudah issued?", "Konfirmasi booking",
                "Cek status tiket", "Flight status", "Status penerbangan saya",
                "Pesanan saya sampai mana?", "Update booking"
            ]],
            
            # Complaint intents
            *[{"text": text.lower(), "intent": "complaint", "entities": {}} for text in [
                "Komplain", "Ada masalah", "Saya kecewa", "Pelayanan buruk",
                "Website error", "Aplikasi tidak bisa diakses", "Sistem bermasalah",
                "Proses booking lama", "Pembayaran gagal", "Ada bug",
                "Tidak bisa login", "Keluhan", "Complain", "Problem",
                "Issue pembayaran", "Gangguan sistem"
            ]],
            
            # Information/FAQ intents
            *[{"text": text.lower(), "intent": "information", "entities": {}} for text in [
                "Info bagasi", "Baggage allowance", "Aturan bagasi",
                "Jam check-in", "Waktu boarding", "Terminal berapa?",
                "Fasilitas pesawat", "Makanan di pesawat", "Wifi gratis?",
                "Asuransi perjalanan", "Dokumentasi perjalanan", "Visa requirements",
                "COVID protocol", "Protokol kesehatan", "Rapid test",
                "Info maskapai", "Fleet information"
            ]],
            
            # Change/Modify booking intents
            *[{"text": text.lower(), "intent": "change_booking", "entities": {}} for text in [
                "Ubah tanggal", "Ganti jadwal", "Reschedule", "Change date",
                "Pindah penerbangan", "Ubah nama penumpang", "Ganti rute",
                "Modifikasi booking", "Edit pesanan", "Update booking",
                "Ubah kelas", "Upgrade seat", "Change passenger",
                "Reschedule penerbangan", "Ganti tiket"
            ]],
            
            # Payment intents
            *[{"text": text.lower(), "intent": "payment", "entities": {}} for text in [
                "Cara bayar", "Metode pembayaran", "Payment method",
                "Bisa bayar pakai apa?", "Transfer bank", "Kartu kredit",
                "E-wallet", "Virtual account", "Installment", "Cicilan",
                "Promo payment", "Diskon pembayaran", "Voucher",
                "Kode promo", "Cashback"
            ]]
        ]
        
    else:  # Default to English
        intents_data = [
            # Greeting intents
            *[{"text": text.lower(), "intent": "greeting", "entities": {}} for text in [
                "Hello", "Hi", "Good morning", "Good afternoon", "Good evening",
                "Hey", "Hi there", "Hello there", "Greetings", "Welcome"
            ]],
            
            # Help/Support intents
            *[{"text": text.lower(), "intent": "help", "entities": {}} for text in [
                "Help", "I need help", "Can you help me?", "Support",
                "How to book a ticket?", "Booking guide", "Tutorial",
                "How to use this app?", "I don't know how to order"
            ]],
            
            # Cancel/Refund intents
            *[{"text": text.lower(), "intent": "cancel", "entities": {}} for text in [
                "Cancel booking", "Refund ticket", "I want to cancel",
                "Cancel my order", "How to cancel?", "Refund process"
            ]],
            
            # Check status intents
            *[{"text": text.lower(), "intent": "check_status", "entities": {}} for text in [
                "Check status", "Flight status", "Booking status",
                "Where is my ticket?", "Is my booking confirmed?", "Order status"
            ]],
            
            # Other intents...
            *[{"text": text.lower(), "intent": "complaint", "entities": {}} for text in [
                "Complaint", "There's a problem", "System error", "Website down"
            ]],
            
            *[{"text": text.lower(), "intent": "information", "entities": {}} for text in [
                "Baggage info", "Check-in time", "Terminal information"
            ]]
        ]
    
    return intents_data

def load_existing_flight_data(language: str = "id") -> List[Dict[str, Any]]:
    """Load existing flight booking data."""
    data_intents_dir = Path("data/intents")
    flight_file = data_intents_dir / f"{language}-book_flight.json"
    
    if not flight_file.exists():
        print(f"Warning: No existing flight data found at {flight_file}")
        return []
    
    try:
        with open(flight_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading flight data: {e}")
        return []

def create_multi_intent_dataset(language: str = "id", sample_size: int = None) -> List[Dict[str, Any]]:
    """Create a multi-intent dataset combining flight booking and other intents."""
    
    # Load existing flight booking data
    flight_data = load_existing_flight_data(language)
    
    if sample_size and len(flight_data) > sample_size:
        # Sample a subset of flight data if specified
        flight_data = random.sample(flight_data, sample_size)
    
    # Add other intent categories
    additional_intents = create_additional_intents(language)
    
    # Combine all data
    multi_intent_data = flight_data + additional_intents
    
    # Shuffle the data
    random.shuffle(multi_intent_data)
    
    return multi_intent_data

def save_multi_intent_data(data: List[Dict[str, Any]], language: str = "id"):
    """Save the multi-intent dataset to a new file."""
    data_intents_dir = Path("data/intents")
    data_intents_dir.mkdir(exist_ok=True, parents=True)
    
    output_file = data_intents_dir / f"{language}-multi_intent.json"
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Multi-intent dataset saved to: {output_file}")
        
        # Print statistics
        intent_counts = {}
        for item in data:
            intent = item.get('intent', 'unknown')
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
        
        print(f"📊 Dataset statistics:")
        print(f"  - Total samples: {len(data)}")
        print(f"  - Unique intents: {len(intent_counts)}")
        print(f"  - Intent distribution:")
        for intent, count in sorted(intent_counts.items()):
            print(f"    - {intent}: {count} samples")
            
        return output_file
        
    except Exception as e:
        print(f"❌ Error saving multi-intent data: {e}")
        return None

def main():
    """Main function to generate multi-intent training data."""
    parser = argparse.ArgumentParser(
        description='Generate multi-intent training data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_multi_intent.py --language=id
  python generate_multi_intent.py --language=en --sample-size=1000
        """
    )
    
    parser.add_argument('--language', '-l', type=str, default='id',
                       help='Language code (default: id)')
    parser.add_argument('--sample-size', type=int,
                       help='Sample size for flight booking data (uses all if not specified)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    print(f"🚀 Generating multi-intent dataset for language: {args.language.upper()}")
    print("=" * 60)
    
    try:
        # Create multi-intent dataset
        data = create_multi_intent_dataset(args.language, args.sample_size)
        
        if not data:
            print("❌ No data generated!")
            return 1
        
        # Save the dataset
        output_file = save_multi_intent_data(data, args.language)
        
        if output_file:
            print("=" * 60)
            print("✅ Multi-intent dataset generation completed!")
            print(f"📄 Output file: {output_file}")
            print(f"🎯 Ready for training with: python train_intent.py --language={args.language}")
            return 0
        else:
            return 1
            
    except Exception as e:
        print(f"❌ Error generating multi-intent dataset: {e}")
        return 1

if __name__ == "__main__":
    exit(main())
