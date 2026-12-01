// Przeplyw ciepla 1D - porownanie wariantow CPU (ten sam algorytm co w gpu.cu)
// u_i^{t+1} = 0.5 * (u_{i-1}^t + u_{i+1}^t), brzegi stale
//
// Warianty:
//   1. skalarny, 1 watek          (wektoryzacja wylaczona - punkt odniesienia)
//   2. auto-wektoryzacja, 1 watek (kompilator sam uzywa AVX2)
//   3. AVX2 recznie, 1 watek      (intrinsics _mm256_*, 8 floatow na instrukcje)
//   4. OpenMP skalarny            (wiele watkow, bez SIMD)
//   5. OpenMP + AVX2              (wiele watkow i SIMD naraz)
//
// Kompilacja (x64 Native Tools for VS 2022):
//   cl /O2 /arch:AVX2 /openmp /EHsc cpu_warianty.cpp
// Uzycie:
//   cpu_warianty [N] [kroki] [watki]          - goracy punkt (100) na srodku preta
//   cpu_warianty plik.txt [kroki] [watki]     - stan poczatkowy wczytany z pliku
//   (domyslnie N = 2^22, kroki = 1000, watki = wszystkie)
// Dla malego N (<= 32) program wypisuje koncowy stan preta z kazdego wariantu.
//
// Format pliku wejsciowego (taki sam jak w cpu/cpu.cpp i gpu.cu):
//   pierwsza linia z danymi : liczba segmentow N
//   kolejne linie           : [nr segmentu] [temperatura]
//   - segmenty numerowane od 0 do N-1, niewymienione maja temperature 0
//   - segmenty 0 i N-1 to brzegi: ich temperatura jest STALA przez cala symulacje
//   - tekst po znaku # to komentarz, puste linie sa pomijane

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <climits>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#include <immintrin.h>
#include <omp.h>

typedef float typ;

// ---------- 1. skalarny, 1 watek ----------
void wariant_skalarny(std::vector<typ>& obecne, int kroki)
{
	int N = (int)obecne.size();
	std::vector<typ> nastepne(obecne);
	typ* a = obecne.data();
	typ* b = nastepne.data();
	for (int t = 0; t < kroki; t++) {
#pragma loop(no_vector)
		for (int i = 1; i < N - 1; i++)
			b[i] = typ(0.5) * (a[i - 1] + a[i + 1]);
		typ* tmp = a; a = b; b = tmp;
	}
	if (a != obecne.data()) obecne.swap(nastepne);
}

// ---------- 2. auto-wektoryzacja, 1 watek ----------
void wariant_auto(std::vector<typ>& obecne, int kroki)
{
	int N = (int)obecne.size();
	std::vector<typ> nastepne(obecne);
	typ* a = obecne.data();
	typ* b = nastepne.data();
	for (int t = 0; t < kroki; t++) {
		for (int i = 1; i < N - 1; i++)
			b[i] = typ(0.5) * (a[i - 1] + a[i + 1]);
		typ* tmp = a; a = b; b = tmp;
	}
	if (a != obecne.data()) obecne.swap(nastepne);
}

// Jeden krok AVX2 dla zakresu [od, do): 8 elementow na raz, reszta skalarnie
static inline void krok_avx2(const typ* a, typ* b, int od, int do_)
{
	const __m256 pol = _mm256_set1_ps(0.5f);
	int i = od;
	for (; i + 8 <= do_; i += 8) {
		__m256 lewy  = _mm256_loadu_ps(a + i - 1);
		__m256 prawy = _mm256_loadu_ps(a + i + 1);
		_mm256_storeu_ps(b + i, _mm256_mul_ps(pol, _mm256_add_ps(lewy, prawy)));
	}
	for (; i < do_; i++)
		b[i] = typ(0.5) * (a[i - 1] + a[i + 1]);
}

// ---------- 3. AVX2 recznie, 1 watek ----------
void wariant_avx2(std::vector<typ>& obecne, int kroki)
{
	int N = (int)obecne.size();
	std::vector<typ> nastepne(obecne);
	typ* a = obecne.data();
	typ* b = nastepne.data();
	for (int t = 0; t < kroki; t++) {
		krok_avx2(a, b, 1, N - 1);
		typ* tmp = a; a = b; b = tmp;
	}
	if (a != obecne.data()) obecne.swap(nastepne);
}

// Jeden krok skalarnie dla zakresu [od, do), wektoryzacja wylaczona
static void krok_skalarny(const typ* a, typ* b, int od, int do_)
{
#pragma loop(no_vector)
	for (int i = od; i < do_; i++)
		b[i] = typ(0.5) * (a[i - 1] + a[i + 1]);
}

typedef void (*krok_fn)(const typ*, typ*, int, int);

// ---------- 4. i 5. OpenMP ----------
// Jeden region rownolegly na cala symulacje. Kazdy watek dostaje staly,
// ciagly kawalek preta (dlugosc = wielokrotnosc 8, zeby AVX2 nie mial reszty
// w srodku). Bariera po kazdym kroku gwarantuje, ze krok t+1 widzi pelny
// wynik kroku t i ze nikt nie nadpisuje bufora, ktory inny watek jeszcze czyta.
void wariant_omp_ogolny(std::vector<typ>& obecne, int kroki, krok_fn krok)
{
	int N = (int)obecne.size();
	std::vector<typ> nastepne(obecne);
	typ* a0 = obecne.data();
	typ* b0 = nastepne.data();
	typ* koniec = a0;
#pragma omp parallel
	{
		int nw = omp_get_num_threads();
		int id = omp_get_thread_num();
		int wnetrze = N - 2;
		// podzial na kawalki o dlugosci bedacej wielokrotnoscia 8
		int kawalek = ((wnetrze / nw) + 7) & ~7;
		int od = 1 + id * kawalek;
		int do_ = (id == nw - 1) ? N - 1 : od + kawalek;
		if (od > N - 1) od = N - 1;
		if (do_ > N - 1) do_ = N - 1;
		typ* a = a0;
		typ* b = b0;
		for (int t = 0; t < kroki; t++) {
			krok(a, b, od, do_);
#pragma omp barrier
			typ* tmp = a; a = b; b = tmp;
		}
#pragma omp single
		koniec = a;
	}
	if (koniec != obecne.data()) obecne.swap(nastepne);
}

void wariant_omp(std::vector<typ>& obecne, int kroki)      { wariant_omp_ogolny(obecne, kroki, krok_skalarny); }
void wariant_omp_avx2(std::vector<typ>& obecne, int kroki) { wariant_omp_ogolny(obecne, kroki, krok_avx2); }

typedef void (*funkcja)(std::vector<typ>&, int);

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
	printf("%-28s", etykieta);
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
	int watki = (argc > 3) ? atoi(argv[3]) : omp_get_max_threads();
	if (N_wczytane < 3 || N_wczytane > INT_MAX || kroki < 1 || watki < 1) {
		printf("N >= 3 (maks. %d), kroki >= 1, watki >= 1\n", INT_MAX);
		return 1;
	}
	int N = (int)N_wczytane;
	omp_set_num_threads(watki);
	printf("dane wejsciowe: %s\n", z_pliku ? argv[1] : "goracy punkt na srodku");

	// Stan poczatkowy: zera + wartosci z pliku (albo goracy punkt na srodku)
	std::vector<typ> start(N, 0);
	for (size_t k = 0; k < nr.size(); k++)
		start[nr[k]] = temp[k];

	size_t bajty = (size_t)N * sizeof(typ);
	printf("N = %d (%.1f MB na bufor), kroki = %d, watki OpenMP = %d\n",
	       N, bajty / 1048576.0, kroki, watki);
	printf("%-28s %10s %9s %10s %12s\n", "wariant", "czas [ms]", "GB/s", "vs skalar", "max |roznica|");

	struct { const char* nazwa; funkcja f; } warianty[] = {
		{ "1. skalarny, 1 watek",      wariant_skalarny },
		{ "2. auto-wektoryzacja",      wariant_auto },
		{ "3. AVX2 recznie, 1 watek",  wariant_avx2 },
		{ "4. OpenMP skalarny",        wariant_omp },
		{ "5. OpenMP + AVX2",          wariant_omp_avx2 },
	};

	std::vector<typ> wzorzec;
	double ms_wzorzec = 0;
	bool zgodne = true;
	std::vector<std::vector<typ>> koncowe;   // stany koncowe do podgladu (male N)

	for (auto& w : warianty) {
		std::vector<typ> u(start);
		auto t0 = std::chrono::steady_clock::now();
		w.f(u, kroki);
		auto t1 = std::chrono::steady_clock::now();
		double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

		if (wzorzec.empty()) { wzorzec = u; ms_wzorzec = ms; }
		double max_roznica = 0;
		for (int i = 0; i < N; i++)
			max_roznica = fmax(max_roznica, fabs((double)u[i] - wzorzec[i]));
		if (max_roznica >= 1e-4) zgodne = false;

		double gbs = 2.0 * bajty * kroki / (ms / 1000.0) / 1e9;
		printf("%-28s %10.2f %9.1f %9.1fx %12g\n", w.nazwa, ms, gbs, ms_wzorzec / ms, max_roznica);
		if (N <= 32) koncowe.push_back(u);
	}

	double suma = 0;
	for (int i = 0; i < N; i++) suma += wzorzec[i];
	printf("suma = %.4f  ->  %s\n", suma, zgodne ? "WSZYSTKIE WARIANTY ZGODNE" : "WYNIKI ROZNE!");

	// Dla malego preta pokaz stan koncowy z kazdego wariantu
	if (N <= 32) {
		printf("\nstan po %d krokach:\n", kroki);
		for (size_t k = 0; k < koncowe.size(); k++)
			drukuj(warianty[k].nazwa, koncowe[k]);
	}
	return zgodne ? 0 : 1;
}
