import gurobipy as gp
import pandas as pd
from gurobipy import GRB

from .member_model import MemberModel

class IndividualModel:

    def __init__(self, community):
        self.community = community

    def solve(self,return_members=False):

        results = {}

        for member in self.community.members:

            model = MemberModel(member, mode="I", contract=self.community.contract, consumer_id=member.consumer_id)

            summary, hourly = model.solve()

            results[member.consumer_id] = {
                "summary": summary,
                "hourly": hourly
            }

        # this "return" is created for settlement analysis' comparison!
        if return_members:
            return {
                    "aggregate": self.aggregate(results),
                    "member_results": results
                    }

        return self.aggregate(results)

    def aggregate(self, member_results):

        T = range(24)

        community_import = [0.0] * 24
        community_export = [0.0] * 24
        exceedance = 0.0
        total_penalty = 0.0

        for cid, res in member_results.items():

            hourly = res["hourly"]
            individual_cap = self.community.contract.individual_capacity_limit_kW[cid]

            for t in T:

                community_import[t] += hourly["p_im"].iloc[t]
                community_export[t] += hourly["p_ex"].iloc[t]
                exceedance += max(0.0, hourly["p_im"].iloc[t] - individual_cap[t])

        # RESULTS FOR REPORTING:
        daily_import = sum(community_import)

        peak_import = max(community_import)

        total_cost = 0

        for cid, res in member_results.items():
            total_cost += res["summary"]["objective (2.1) = C + D_L [DKK]"]
            total_penalty += res["summary"]["penalty cost [DKK]"]

        return {
            "member_results": member_results,
            "community_import": community_import,
            "community_export": community_export,
            "daily_import": daily_import,
            "peak_import": peak_import,
            "exceedance": exceedance,
            "total_cost": total_cost,
            "tariff_discount_ratio": self.community.contract.tariff_discount_ratio,
            "penalty_rate": self.community.contract.penalty_DKK_per_kWh,
            "total_penalty": total_penalty
        }

