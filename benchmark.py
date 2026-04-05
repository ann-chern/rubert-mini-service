import time
import threading
import requests
import statistics
import psutil
import numpy as np
import argparse
import csv
from datetime import datetime

DEFAULT_URL = 'http://localhost:8000/embed'
DEFAULT_TOTAL = 200
DEFAULT_CONCURRENCY = 10

TEXTS = [
    "Привет, как дела?",
    "Сегодня дэдлайн по заданию.",
    "Какой прогноз погоды на завтра?",
    "Купить авокадо и огурцы.",
    "Нужно больше гулять весной, это такая прекрасная пора.",
    "Beautiful is better than ugly.",
    "Explicit is better than implicit.",
    "Simple is better than complex.",
    "Complex is better than complicated.",
    "Flat is better than nested.",
    "Sparse is better than dense.",
    "Readability counts.",
    "Special cases aren't special enough to break the rules.",
    "Although practicality beats purity.",
    "Errors should never pass silently.",
    "Unless explicitly silenced.",
    "In the face of ambiguity, refuse the temptation to guess.",
    "There should be one-- and preferably only one --obvious way to do it.",
    "Although that way may not be obvious at first unless you're Dutch.",
    "Now is better than never.",
    "Although never is often better than right now.",
    "If the implementation is hard to explain, it's a bad idea.",
    "If the implementation is easy to explain, it may be a good idea.",
    "Namespaces are one honking great idea -- let's do more of those!"
] * 20


latencies = []
model_inference_times = []
errors = 0
lock = threading.Lock()

cpu_usage = []
mem_usage = []
stop_monitor = False

def worker(requests_per_worker, text_list, url):
    """Функция одного воркера, отправляет запросы."""
    global errors, model_inference_times
    for i in range(requests_per_worker):
        text = text_list[i % len(text_list)]
        try:
            start = time.perf_counter()
            resp = requests.post(url, json={'text': text}, timeout=30)
            end = time.perf_counter()
            if resp.status_code == 200:
                data = resp.json()
                inference_time_ms = data.get('inference_time_ms')
                if inference_time_ms is not None:
                    with lock:
                        model_inference_times.append(inference_time_ms)
                latency_ms = (end - start) * 1000
                with lock:
                    latencies.append(latency_ms)
            else:
                with lock:
                    errors += 1
        except Exception as e:
            print(f'Request error: {e}')
            with lock:
                errors += 1

def monitor_resources(interval=0.5):
    """Фоновый сбор CPU и Memory usage."""
    global stop_monitor
    while not stop_monitor:
        cpu_usage.append(psutil.cpu_percent(interval=interval))
        mem_usage.append(psutil.virtual_memory().percent)

def save_results_to_csv(results, filename='benchmark_results.csv'):
    """Сохраняет агрегированные результаты в CSV."""
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Metric', 'Value'])
        for key, value in results.items():
            writer.writerow([key, value])
    print(f'Results saved to {filename}')

def main():
    parser = argparse.ArgumentParser(description='Benchmark for rubert-mini-frida inference service')
    parser.add_argument('--url', type=str, default=DEFAULT_URL, help='Service URL')
    parser.add_argument('--total', type=int, default=DEFAULT_TOTAL, help='Total number of requests')
    parser.add_argument('--concurrency', type=int, default=DEFAULT_CONCURRENCY, help='Number of concurrent workers')
    parser.add_argument('--output-prefix', type=str, default='benchmark', help='Prefix for output files')
    args = parser.parse_args()

    print(f'Starting benchmark: {args.total} requests, concurrency {args.concurrency}')
    print(f'Target URL: {args.url}')

    monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
    monitor_thread.start()

    threads = []
    req_per_thread = args.total // args.concurrency
    remainder = args.total % args.concurrency

    start_time = time.perf_counter()

    for i in range(args.concurrency):
        extra = 1 if i < remainder else 0
        t = threading.Thread(target=worker, args=(req_per_thread + extra, TEXTS, args.url))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    global stop_monitor
    stop_monitor = True
    monitor_thread.join(timeout=1)

    total_success = len(latencies)
    success_rate = (total_success / args.total) * 100 if args.total > 0 else 0

    if latencies:
        p50 = statistics.median(latencies)
        p95 = np.percentile(latencies, 95)
        p99 = np.percentile(latencies, 99)
        avg_latency = statistics.mean(latencies)
        total_time_sec = time.perf_counter() - start_time
        rps = total_success / total_time_sec
    else:
        p50 = p95 = p99 = avg_latency = rps = 0.0
    if model_inference_times:
        inf_p50 = np.percentile(model_inference_times, 50)
        inf_p95 = np.percentile(model_inference_times, 95)
        inf_p99 = np.percentile(model_inference_times, 99)
        inf_avg = statistics.mean(model_inference_times)
    else:
        inf_avg = inf_p50 = inf_p95 = inf_p99 = 0.0

    avg_cpu = statistics.mean(cpu_usage) if cpu_usage else 0
    max_cpu = max(cpu_usage) if cpu_usage else 0
    avg_mem = statistics.mean(mem_usage) if mem_usage else 0

    print('\n=== Benchmark Results ===')
    print(f'Total requests:    {args.total}')
    print(f'Successful:        {total_success} ({success_rate:.1f}%)')
    print(f'Errors:            {errors}')
    print(f'Latency (avg):      {avg_latency:.2f} ms')
    print(f'Latency P50:        {p50:.2f} ms')
    print(f'Latency P95:        {p95:.2f} ms')
    print(f'Latency P99:        {p99:.2f} ms')
    print(f'Throughput (RPS):   {rps:.2f} req/s')
    print(f'CPU usage (avg):    {avg_cpu:.1f}%')
    print(f'CPU usage (max):    {max_cpu:.1f}%')
    print(f'Memory usage (avg): {avg_mem:.1f}%')
    print(f'Model inference time (avg): {inf_avg:.2f} ms')
    print(f'Model inference time P50:   {inf_p50:.2f} ms')
    print(f'Model inference time P95:   {inf_p95:.2f} ms')
    print(f'Model inference time P99:   {inf_p99:.2f} ms')

    results_dict = {
        'total_requests': args.total,
        'successful_requests': total_success,
        'errors': errors,
        'success_rate_%': round(success_rate, 2),
        'avg_latency_ms': round(avg_latency, 2),
        'p50_latency_ms': round(p50, 2),
        'p95_latency_ms': round(p95, 2),
        'p99_latency_ms': round(p99, 2),
        'throughput_rps': round(rps, 2),
        'avg_cpu_%': round(avg_cpu, 1),
        'max_cpu_%': round(max_cpu, 1),
        'avg_memory_%': round(avg_mem, 1),
        'timestamp': datetime.now().isoformat()
    }
    save_results_to_csv(results_dict, f'{args.output_prefix}_results.csv')

if __name__ == '__main__':
    main()