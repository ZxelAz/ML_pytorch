# Same input variables as bkg_morphing_dnn_ggf_vbf_VBFvars_SelectedPair_input_variables
# (SPANet pairing without b-tagging: Higgs jets from JetGoodFromHiggsOrdered,
# VBF jets from JetGoodVBFSelectedPair), plus the masses of the 4 Higgs jets
# and of the 2 VBF jets, as dnn_VBFvarsJetMasses_input_variables in
# AnalysisConfigs/configs/HH4b_common/dnn_input_variables.py (e.g.
# spanet_12_01_12_Nobtag_DATA_DNNVarsJetMasses_2024_parking_presel_ptreg).
# The b-tagging scores of the Higgs jets are not used, as they define the 2b
# and 4b regions that the morphing compares.
from collections import OrderedDict

dnn_input_variables = OrderedDict(
    {
        # Event-level global variables
        "centrality_higgs_leading_vbf": [
            "events",
            "centralityHiggsLeadingJetGoodVBFSelectedPair",
        ],
        "centrality_higgs_subleading_vbf": [
            "events",
            "centralityHiggsSubLeadingJetGoodVBFSelectedPair",
        ],
        "deta_vbf_jets": ["events", "detaJetGoodVBFSelectedPair"],
        "mjj_vbf_jets": ["events", "mjjJetGoodVBFSelectedPair"],
        "HT": ["events", "HT"],
        "maxDeltaR_Higgjj": ["events", "dR_max"],
        "minDeltaR_Higgjj": ["events", "dR_min"],
        "sigma_over_higgs1_reco_mass": ["events", "sigma_over_higgs1_reco_mass"],
        "sigma_over_higgs2_reco_mass": ["events", "sigma_over_higgs2_reco_mass"],
        # HH system
        "hh_CosThetaStar_CS": ["HH", "Costhetastar_CS"],
        "hh_vec_DeltaEta": ["HH", "dEta"],
        "hh_vec_DeltaPhi": ["HH", "dPhi"],
        "hh_vec_DeltaR": ["HH", "dR"],
        "hh_vec_eta": ["HH", "eta"],
        "hh_vec_mass": ["HH", "mass"],
        "hh_vec_phi": ["HH", "phi"],
        "hh_vec_pt": ["HH", "pt"],
        # Leading Higgs
        "higgs1_DeltaEtajj": ["HiggsLeading", "dEta"],
        "higgs1_DeltaPhijj": ["HiggsLeading", "dPhi"],
        "higgs1_dR": ["HiggsLeading", "dR"],
        "higgs1_reco_eta": ["HiggsLeading", "eta"],
        "higgs1_helicityCosTheta": ["HiggsLeading", "helicityCosTheta"],
        "higgs1_reco_phi": ["HiggsLeading", "phi"],
        "higgs1_reco_mass": ["HiggsLeading", "mass"],
        "higgs1_reco_pt": ["HiggsLeading", "pt"],
        # SubLeading Higgs
        "higgs2_DeltaEtajj": ["HiggsSubLeading", "dEta"],
        "higgs2_DeltaPhijj": ["HiggsSubLeading", "dPhi"],
        "higgs2_dR": ["HiggsSubLeading", "dR"],
        "higgs2_reco_eta": ["HiggsSubLeading", "eta"],
        "higgs2_helicityCosTheta": ["HiggsSubLeading", "helicityCosTheta"],
        "higgs2_reco_phi": ["HiggsSubLeading", "phi"],
        "higgs2_reco_mass": ["HiggsSubLeading", "mass"],
        "higgs2_reco_pt": ["HiggsSubLeading", "pt"],
        # Higgs jets
        "higgs1_reco_jet1_pt": ["JetGoodFromHiggsOrdered:0", "pt"],
        "higgs1_reco_jet1_eta": ["JetGoodFromHiggsOrdered:0", "eta"],
        "higgs1_reco_jet1_phi": ["JetGoodFromHiggsOrdered:0", "phi"],
        "higgs1_reco_jet1_mass": ["JetGoodFromHiggsOrdered:0", "mass"],
        "higgs1_reco_jet2_pt": ["JetGoodFromHiggsOrdered:1", "pt"],
        "higgs1_reco_jet2_eta": ["JetGoodFromHiggsOrdered:1", "eta"],
        "higgs1_reco_jet2_phi": ["JetGoodFromHiggsOrdered:1", "phi"],
        "higgs1_reco_jet2_mass": ["JetGoodFromHiggsOrdered:1", "mass"],
        "higgs2_reco_jet1_pt": ["JetGoodFromHiggsOrdered:2", "pt"],
        "higgs2_reco_jet1_eta": ["JetGoodFromHiggsOrdered:2", "eta"],
        "higgs2_reco_jet1_phi": ["JetGoodFromHiggsOrdered:2", "phi"],
        "higgs2_reco_jet1_mass": ["JetGoodFromHiggsOrdered:2", "mass"],
        "higgs2_reco_jet2_pt": ["JetGoodFromHiggsOrdered:3", "pt"],
        "higgs2_reco_jet2_eta": ["JetGoodFromHiggsOrdered:3", "eta"],
        "higgs2_reco_jet2_phi": ["JetGoodFromHiggsOrdered:3", "phi"],
        "higgs2_reco_jet2_mass": ["JetGoodFromHiggsOrdered:3", "mass"],
        # VBF jets
        "vbf_jet1_pt": ["JetGoodVBFSelectedPair:0", "pt"],
        "vbf_jet1_eta": ["JetGoodVBFSelectedPair:0", "eta"],
        "vbf_jet1_phi": ["JetGoodVBFSelectedPair:0", "phi"],
        "vbf_jet1_mass": ["JetGoodVBFSelectedPair:0", "mass"],
        "vbf_jet2_pt": ["JetGoodVBFSelectedPair:1", "pt"],
        "vbf_jet2_eta": ["JetGoodVBFSelectedPair:1", "eta"],
        "vbf_jet2_phi": ["JetGoodVBFSelectedPair:1", "phi"],
        "vbf_jet2_mass": ["JetGoodVBFSelectedPair:1", "mass"],
    }
)
