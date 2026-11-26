#include "wavfile.h"
#include "PianoModal.h"

WavReader wr;
std::vector<float> targetL, targetR;
int numSamples = 0;
int sampleRate = 22050;

PianoModal::ModalData md;

int main()
{
	wr.OpenWAV("D:/Projects/c++/PianoModal/test/036C.wav");
	numSamples = wr.GetNumSamples();
	sampleRate = wr.GetSampleRate();
	targetL.resize(numSamples);
	targetR.resize(numSamples);
	wr.ReadBlock(targetL.data(), targetR.data(), numSamples);
	md.Analyze(targetL.data(), numSamples, 36, sampleRate);
}
