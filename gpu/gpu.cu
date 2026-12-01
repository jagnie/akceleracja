// Przeplyw ciepla 1D - najprostsza wersja GPU (CUDA)
// u_i^{t+1} = 0.5 * (u_{i-1}^t + u_{i+1}^t), brzegi stale
//
// Kompilacja:  nvcc -O2 -o gpu gpu.cu
// Uzycie:
//   gpu [N] [kroki]          - goracy punkt (100) na srodku preta
//   gpu plik.txt [kroki]     - stan poczatkowy wczytany z pliku
//   (domyslnie N = 2^22, kroki = 1000)
// Dla malego N (<= 32) program wypisuje koncowy stan preta z CPU i z GPU.
//
// Format pliku wejsciowego (taki sam jak w cpu/cpu.cpp):
//   pierwsza linia z danymi : liczba segmentow N
//   kolejne linie           : [nr segmentu] [temperatura]
//   - segmenty numerowane od 0 do N-1, niewymienione maja temperature 0
//   - segmenty 0 i N-1 to brzegi: ich temperatura jest STALA przez cala symulacje
//   - tekst po znaku # to komentarz, puste linie sa pomijane
//
// Program liczy to samo na CPU i na GPU, porownuje wyniki i podaje czasy.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <climits>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#include <cuda_runtime.h>

typedef float typ;

// Sprawdzanie bledow CUDA - bez tego bledy GPU "znikaja" po cichu
#define CUDA_OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
	printf("Blad CUDA: %s (%s:%d)\n", cudaGetErrorString(e), __FILE__, __LINE__); \
	exit(1); } } while (0)

// Jeden watek = jeden element preta, jedno uruchomienie = jeden krok czasowy
__global__ void krok_gpu(const typ* we, typ* wy, int N)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i > 0 && i < N - 1) {
		wy[i] = typ(0.5) * (we[i - 1] + we[i + 1]);
	}
}

// Wersja CPU (ta sama co w cpu/cpu.cpp) jako wzorzec do porownania
void symulacja_cpu(std::vector<typ>& obecne, int kroki)
{
	int N = (int)obecne.size();
	std::vector<typ> nastepne(obecne);
	for (int t = 0; t < kroki; t++) {
		for (int i = 1; i < N - 1; i++)
			nastepne[i] = typ(0.5) * (obecne[i - 1] + obecne[i + 1]);
		obecne.swap(nastepne);
	}
}

// Czy tekst jest liczba calkowita (wtedy argument to N, a nie nazwa pliku)
bool to_liczba(const char* s)
{
	char* koniec;
	strtoll(s, &koniec, 10);
	return koniec != s && *koniec == '\0';
}

// Wczytuje stan poczatkowy z pliku (format jak w cpu/cpu.cpp).
// Zwraca false przy bledzie.
bool wczytaj_plik(const char* nazwa, long long& N, std::vector<long long>& nr, std::vector<typ>& temp)
{
	std::ifstream plik(nazwa);
	if (!plik) {
		printf("Blad: nie mozna otworzyc pliku '%s'\n", nazwa);
		return false;
	}

	N = -1;
	std::string linia;
	int nr_linii = 0;
	while (std::getline(plik, linia)) {
		nr_linii++;
		size_t hash = linia.find('#');                 // usun komentarz
		if (hash != std::string::npos) linia.erase(hash);
		bool pusta = linia.find_first_not_of(" \t\r") == std::string::npos;

		std::istringstream ss(linia);
		std::string smieci;
		if (N < 0) {
			// pierwsza linia z danymi: liczba segmentow
			if (pusta) continue;
			if (!(ss >> N) || ss >> smieci || N < 3) {
				printf("Blad (linia %d): oczekiwano liczby segmentow N >= 3\n", nr_linii);
				return false;
			}
			continue;
		}

		if (pusta) continue;
		long long i;
		double t;
		if (!(ss >> i) || !(ss >> t) || ss >> smieci) {
			printf("Blad (linia %d): oczekiwano '[nr segmentu] [temperatura]'\n", nr_linii);
			return false;
		}
		if (i < 0 || i >= N) {
			printf("Blad (linia %d): nr segmentu %lld poza zakresem 0..%lld\n", nr_linii, i, N - 1);
			return false;
		}
		nr.push_back(i);
		temp.push_back((typ)t);
	}

	if (N < 0) {
		printf("Blad: plik '%s' nie zawiera liczby segmentow\n", nazwa);
		return false;
	}
	return true;
}

void drukuj(const char* etykieta, const std::vector<typ>& u)
{
	printf("%s:", etykieta);
	for (size_t i = 0; i < u.size(); i++) printf(" %5.1f", u[i]);
	printf("\n");
}

int main(int argc, char** argv)
{
	// Wejscie: albo plik, albo samo N (goracy punkt na srodku)
	const bool z_pliku = (argc > 1 && !to_liczba(argv[1]));
	long long N_wczytane = 1 << 22;
	std::vector<long long> nr;               // numery segmentow
	std::vector<typ> temp;                   // ich temperatury

	if (z_pliku) {
		if (!wczytaj_plik(argv[1], N_wczytane, nr, temp)) return 1;
	} else {
		if (argc > 1) N_wczytane = atoll(argv[1]);
		if (N_wczytane >= 3) { nr.push_back(N_wczytane / 2); temp.push_back(100); }
	}
	int kroki = (argc > 2) ? atoi(argv[2]) : 1000;
	if (N_wczytane < 3 || N_wczytane > INT_MAX || kroki < 1) {
		printf("N >= 3 (maks. %d), kroki >= 1\n", INT_MAX);
		return 1;
	}
	int N = (int)N_wczytane;

	cudaDeviceProp prop;
	CUDA_OK(cudaGetDeviceProperties(&prop, 0));
	printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
	printf("dane wejsciowe: %s\n", z_pliku ? argv[1] : "goracy punkt na srodku");

	// Stan poczatkowy: zera + wartosci z pliku (albo goracy punkt na srodku)
	std::vector<typ> start(N, 0);
	for (size_t k = 0; k < nr.size(); k++)
		start[nr[k]] = temp[k];

	// ---------- CPU ----------
	std::vector<typ> wynik_cpu(start);
	auto t0 = std::chrono::steady_clock::now();
	symulacja_cpu(wynik_cpu, kroki);
	auto t1 = std::chrono::steady_clock::now();
	double ms_cpu = std::chrono::duration<double, std::milli>(t1 - t0).count();

	// ---------- GPU ----------
	size_t bajty = (size_t)N * sizeof(typ);
	typ *d_obecne, *d_nastepne;
	CUDA_OK(cudaMalloc(&d_obecne, bajty));
	CUDA_OK(cudaMalloc(&d_nastepne, bajty));
	// Do obu buforow, zeby brzegi mialy te sama wartosc po zamianie
	CUDA_OK(cudaMemcpy(d_obecne, start.data(), bajty, cudaMemcpyHostToDevice));
	CUDA_OK(cudaMemcpy(d_nastepne, start.data(), bajty, cudaMemcpyHostToDevice));

	int watki = 256;                              // watki w bloku
	int bloki = (N + watki - 1) / watki;          // tyle blokow, zeby pokryc caly pret

	cudaEvent_t e0, e1;
	CUDA_OK(cudaEventCreate(&e0));
	CUDA_OK(cudaEventCreate(&e1));

	CUDA_OK(cudaEventRecord(e0));
	for (int t = 0; t < kroki; t++) {
		krok_gpu<<<bloki, watki>>>(d_obecne, d_nastepne, N);
		typ* tmp = d_obecne; d_obecne = d_nastepne; d_nastepne = tmp;   // zamiana buforow
	}
	CUDA_OK(cudaGetLastError());
	CUDA_OK(cudaEventRecord(e1));
	CUDA_OK(cudaEventSynchronize(e1));
	float ms_gpu = 0;
	CUDA_OK(cudaEventElapsedTime(&ms_gpu, e0, e1));

	std::vector<typ> wynik_gpu(N);
	CUDA_OK(cudaMemcpy(wynik_gpu.data(), d_obecne, bajty, cudaMemcpyDeviceToHost));

	// ---------- porownanie ----------
	double max_roznica = 0, suma_cpu = 0, suma_gpu = 0;
	for (int i = 0; i < N; i++) {
		max_roznica = fmax(max_roznica, fabs((double)wynik_cpu[i] - wynik_gpu[i]));
		suma_cpu += wynik_cpu[i];
		suma_gpu += wynik_gpu[i];
	}

	// Minimalny ruch w pamieci na krok: odczyt N + zapis N elementow
	double gbs = 2.0 * bajty * kroki / (ms_gpu / 1000.0) / 1e9;

	printf("N = %d, kroki = %d\n", N, kroki);
	printf("CPU: %10.2f ms\n", ms_cpu);
	printf("GPU: %10.2f ms  (bez kopiowania danych, ~%.1f GB/s)\n", ms_gpu, gbs);
	printf("przyspieszenie: %.1fx\n", ms_cpu / ms_gpu);
	printf("suma CPU = %.4f, suma GPU = %.4f\n", suma_cpu, suma_gpu);
	printf("max |CPU - GPU| = %g  ->  %s\n", max_roznica,
	       max_roznica < 1e-4 ? "WYNIKI ZGODNE" : "WYNIKI ROZNE!");

	// Dla malego preta pokaz stan koncowy (do porownania z podgladem cpu/cpu.cpp)
	if (N <= 32) {
		printf("\nstan po %d krokach:\n", kroki);
		drukuj("CPU", wynik_cpu);
		drukuj("GPU", wynik_gpu);
	}

	cudaFree(d_obecne);
	cudaFree(d_nastepne);
	return max_roznica < 1e-4 ? 0 : 1;
}
