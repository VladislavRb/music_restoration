import math
import json
import argparse
import matplotlib.pyplot as plt


def plot_vocals(train_metrics_path: str):
    with open(train_metrics_path, 'r') as f:
        train_metrics = json.load(f)
    train_metrics = [epoch_data for epoch_data in train_metrics if all(not math.isnan(v) for v in epoch_data.values())]

    epochs = [d['epoch'] for d in train_metrics]

    d_clean = [d['avg_train_d_clean_loss'] for d in train_metrics]
    d_noisy = [d['avg_train_d_noisy_loss'] for d in train_metrics]
    g_loss = [d['avg_train_g_loss'] for d in train_metrics]
    g_cond = [d['avg_train_g_cond_loss'] for d in train_metrics]

    val_loss = [d['avg_val_loss'] for d in train_metrics]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, d_clean, label='D clean loss')
    plt.plot(epochs, d_noisy, label='D noisy loss')
    plt.plot(epochs, g_loss, label='G loss')
    plt.plot(epochs, g_cond, label='G cond loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('[Vocals] Train Losses')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, val_loss, label='Val loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('[Vocals] Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_dbo(train_metrics_path: str):
    with open(train_metrics_path, 'r') as f:
        train_metrics = json.load(f)

    stem_name = None
    if 'bass' in train_metrics_path:
        stem_name = 'bass'
    elif 'drums' in train_metrics_path:
        stem_name = 'drums'
    elif 'other' in train_metrics_path:
        stem_name = 'other'
    else:
        stem_name = '_'

    epochs = [d['epoch'] for d in train_metrics]

    train_loss = [d['train_loss'] for d in train_metrics]
    val_loss = [d['val_loss'] for d in train_metrics]
    learning_rate = [d['learning_rate'] for d in train_metrics]
    unfrozen_blocks = [d['unfrozen_blocks'] for d in train_metrics]

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_loss, label='Train loss', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'[{stem_name}] Train Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, val_loss, label='Val loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'[{stem_name}] Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    is_fine_tuning = max(unfrozen_blocks) > 0
    if is_fine_tuning:
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))

        axes[0].plot(epochs, learning_rate, label='Learning rate')
        axes[0].set_title(f'[{stem_name}] Learning rate progression')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('LR')
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(epochs, unfrozen_blocks, label='Unfrozen blocks', color='red')
        axes[1].set_title(f'[{stem_name}] Unfrozen blocks progression')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('UB')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()
    else:
        plt.figure(figsize=(6, 4))
        plt.plot(epochs, learning_rate, label='Learning rate')
        plt.xlabel('Epoch')
        plt.ylabel('LR')
        plt.title(f'[{stem_name}] Learning rate progression')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


def plot_comparison():
    def plot_comparison_for_stem(ax, stem_name):
        with open(f'saved_results/{stem_name}_train_metrics.json', 'r') as f:
            train_from_scratch_metrics = json.load(f)

            train_from_scratch_epochs = [d['epoch'] for d in train_from_scratch_metrics]
            train_from_scratch_val_loss = [d['val_loss'] for d in train_from_scratch_metrics]

        with open(f'saved_results/FT_{stem_name}_train_metrics.json', 'r') as f:
            finetuning_metrics = json.load(f)

            finetuning_epochs = [d['epoch'] for d in finetuning_metrics]
            finetuning_val_loss = [d['val_loss'] for d in finetuning_metrics]

        ax.plot(train_from_scratch_epochs, train_from_scratch_val_loss, label='training from scratch', color='red')
        ax.plot(finetuning_epochs, finetuning_val_loss, label='finetuning', color='blue')
        ax.set_title(f'[{stem_name}] Validation loss progression')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation loss')
        ax.legend()
        ax.grid(True)

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(22, 7))

    plot_comparison_for_stem(axes[0], 'bass')
    plot_comparison_for_stem(axes[1], 'drums')
    plot_comparison_for_stem(axes[2], 'other')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Training progress plot")
    parser.add_argument("--v", type=str, default=None)
    parser.add_argument("--dbo", type=str, default=None)
    parser.add_argument("--c", action="store_true")
    args = parser.parse_args()

    if args.v:
        plot_vocals(args.v)
    if args.dbo:
        plot_dbo(args.dbo)
    if args.c:
        plot_comparison()
