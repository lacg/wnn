/* The rank lookup's running state (mcu/wnn_rank.h): 1.6 KB of RAM instead of the frame and the address list. */
#ifndef WNN_RANK_STATE_H
#define WNN_RANK_STATE_H

#include <stdint.h>

typedef struct
{
	uint8_t level[WNN_RANK_SOURCES];             /* cuts passed, per source */
	uint32_t rank[WNN_NEURONS];
	uint32_t dirty[WNN_NEURONS / 4];             /* one byte per neuron (little-endian): its rank moved since the last lookup */
	uint8_t fired[WNN_NEURONS];
	int32_t sum[4];                              /* per bank: excitatory minus inhibitory cells that fire */
} wnn_rank_t;

#endif /* WNN_RANK_STATE_H */
