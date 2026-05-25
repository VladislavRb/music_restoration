
import torch
import torchaudio

from network import MultiStage_denoise
import omegaconf


class Denoiser:
    def __init__(self, ckpt_path) -> None:

        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')


        args={
            "sample_rate_denoiser": 22050,
            "segment_size": 5 ,#in seconds
            "activation": "elu",
            "use_csff": False,
            "use_SAM": True,
            "use_cam": False,
            "use_fam": False,
            "use_fencoding": True,
            "use_tdf": False,
            "use_alttdfs": False,
            "num_tfc": 3,
            "num_stages": 2,
            "depth": 6,
            "f_dim": 513, #hardcoded, depends on the stft window
            "stft_win_size": 1024,
            "stft_hop_size": 256
        }

        args=omegaconf.OmegaConf.create(args)
        self.args=args

        self.sample_rate=22050


        self.denoiser=MultiStage_denoise(unet_args=args)
        self.denoiser.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        self.denoiser.to(self.device)

    def __call__(self, x, fs):

        x=torch.tensor(x).to(self.device)
        x_in=x

        if fs!=self.sample_rate:

            x=torchaudio.functional.resample(x, fs, self.sample_rate)

        x=self.apply_denoiser(x)
        
        if fs!=self.sample_rate:

            x=torchaudio.functional.resample(x, self.sample_rate, fs)   
        

        x=x.cpu()

        return x
    
    def apply_denoiser(self,x):

        segment_size=self.args.sample_rate_denoiser*self.args.segment_size
        length_data=x.shape[-1]
        overlapsize=1024 #hardcoded for now
        window=torch.hamming_window(window_length=2*overlapsize).to(self.device)
        window_left=window[:overlapsize]
        window_right=window[overlapsize:]
        audio_finished=False
        pointer=0
        denoised_data=torch.zeros_like(x)
        #numchunks=torch.ceil(torch.Tensor(lenght_data/segment_size)).int()
        while (not(audio_finished)):
            #for i in tqdm(range(numchunks)):
            print("Processing "+ str(pointer)+ " of "+str(length_data)+" samples")
            if pointer+segment_size<length_data:
                segment=x[:,pointer:pointer+segment_size]
                x_den=self.apply_denoiser_model(segment)
                if pointer==0:
                    x_den=torch.cat((x_den[:,0:int(segment_size-overlapsize)], x_den[:,int(segment_size-overlapsize):segment_size]*window_right), axis=-1)
                else:
                    x_den=torch.cat((x_den[...,0:int(overlapsize)]*window_left, x_den[:,int(overlapsize):int(segment_size-overlapsize)], x_den[:,int(segment_size-overlapsize):segment_size]*window_right), axis=-1)
                denoised_data[:,pointer:pointer+segment_size]+=x_den
                pointer+=(segment_size-overlapsize)
            else:
                segment=x[:,pointer:]
                lensegment=segment.shape[-1]
                segment=torch.cat((segment, torch.zeros(segment.shape[0],segment_size-lensegment).to(self.device)),-1)
                audio_finished=True
                x_den=self.apply_denoiser_model(segment)
                if pointer!=0:
                    x_den=torch.cat((x_den[...,0:int(overlapsize)]*window_left, x_den[:,int(overlapsize):int(segment_size-overlapsize)]), axis=-1)
                denoised_data[:,pointer:]+=x_den[...,0:lensegment]

        return denoised_data



    def apply_denoiser_model(self, x):
        win_size=self.args.stft_win_size
        hop_size=self.args.stft_hop_size

        window=torch.hamming_window(window_length=win_size).to(self.device)
        x=torch.cat((x, torch.zeros(x.shape[0],win_size).to(self.device)),-1)
        X=torch.stft(x, win_size, hop_length=hop_size,window=window,center=False,return_complex=True, onesided=True)
        X=torch.view_as_real(X)
        X=X.permute(0,3,2,1) #shape= (batch_size, R/I, time, freq)
        
        with torch.no_grad():
            pred = self.denoiser(X)

        if self.args.num_stages>1:
            pred=pred[0]

        pred=pred.permute(0,3,2,1).contiguous()
        pred=torch.view_as_complex(pred)
        print(pred.shape, pred.dtype, window.shape)
        pred_time=torch.istft(pred, win_size, hop_length=hop_size, window=window, center=False, onesided=True, return_complex=False)

        return pred_time[...,0:x.shape[-1]]
    



if __name__ == "__main__":
    # Define paths
    ckpt_path = 'checkpoint_denoiser'

    input_audio_path = 'audio_examples/1st_Movement-Allegro_mod_-_PHILADELPHIA_SYMPHONY_ORCHESTRA_noisy_input.wav'
    output_audio_path = input_audio_path+"_denoised.wav"

    # Load audio
    waveform, sample_rate = torchaudio.load(input_audio_path)

    # Initialize the denoiser
    denoiser = Denoiser(ckpt_path)

    # Apply denoiser
    output_waveform = denoiser(waveform, sample_rate)

    # Save output
    torchaudio.save(output_audio_path, output_waveform, sample_rate)
    print(f"Processed audio saved to {output_audio_path}")