/* CTRL-202: one replay source for the host (parity) and the Cortex-M4 bench (parity + instruction counts).
 * Target: semihosting file reads and insnmark.c's markers; host: stdio, markers are nothing. */
#ifndef REPLAY_IO_H
#define REPLAY_IO_H

#ifdef __arm__
#include "../bench.h"
#include <string.h>
#define MARK_BEGIN() __asm__ volatile("mov r11, r11" ::: "memory")
#define MARK_END() __asm__ volatile("mov r10, r10" ::: "memory")

static int sh_call(int op, void *args)
{
	register int r0 __asm__("r0") = op;
	register void *r1 __asm__("r1") = args;
	__asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
	return r0;
}

static int io_open(const char *path)
{
	uint32_t a[3] = {(uint32_t)path, 1u /* "rb" */, (uint32_t)strlen(path)};
	return sh_call(0x01, a);
}

/* 1 when exactly n bytes were read. */
static int io_read(int fd, void *buf, uint32_t n)
{
	uint32_t a[3] = {(uint32_t)fd, (uint32_t)buf, n};
	return sh_call(0x06, a) == 0;
}
#else
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define MARK_BEGIN() ((void)0)
#define MARK_END() ((void)0)
static FILE *g_file;

static int io_open(const char *path)
{
	g_file = fopen(path, "rb");
	return g_file ? 0 : -1;
}

static int io_read(int fd, void *buf, uint32_t n)
{
	(void)fd;
	return fread(buf, 1, n, g_file) == n;
}

static void report(const char *label, uint32_t v)
{
	printf("%s\t%u\n", label, v);
}
#endif

/* |a - b| in millionths, saturating (a report without floating-point printing). */
static uint32_t millionths(double d)
{
	d = (d < 0 ? -d : d) * 1e6;
	return d > 4e9 ? 4000000000u : (uint32_t)(d + 0.5);
}

#endif /* REPLAY_IO_H */
